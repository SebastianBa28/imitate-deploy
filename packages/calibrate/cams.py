"""Live camera -> world calibration from a ChArUco board: writes cam_world_calib.json.

    cd packages/deploy
    pixi run -e hw calib-cams                     # oak_node must NOT be running (the script opens the OAKs)
    pixi run -e hw calib-cams --resolve ../../raw_data/calib/cams_dec05      # solve a saved run again, no cameras

A preview window shows both cameras with the detected board corners. Keys (in the preview window, or typed in the terminal followed by Enter):
    ENTER  capture (or SPACE): ~5 frames per camera; refused if the board moved during them
    d      delete the last capture
    q      solve, print the checks, write the run folder, then ask before overwriting the station's file

1. FIRST capture: the board lying FLAT on the table, seen by every camera. It defines the world frame (origin at the
   board's top-left chessboard corner, x along the rows, y towards the board's top edge, z up).
2. Then 15-30 captures with the board held still, tilted, in the overlap of both views, at different distances
   (the depth correction needs >= 15 cm of spread to fit its offset).
After every capture from the 3rd on, a quick solve prints the reprojection RMS and the cross-camera check.

Run folder <repo>/raw_data/calib/cams_<mon><day>[_N]/: session.json (board, cameras, K, dist), captures.json (the
detections: corner ids, pixels, sensor depth), pNN_<cam>.jpg, and the solved cam_world_calib.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate import live, solve

BOARD = {"squares_x": 7, "squares_y": 5, "square_mm": 30.0, "marker_mm": 22.0, "dictionary": "DICT_5X5_100",
         "z_mm": 7.0}   # the current board, 7 mm thick (calib_dec1 and earlier used 5 mm); z_mm = surface above the table
MIN_CORNERS = 6


def detect(det, gray):
    """(ids (n,), uv (n,2)) or None."""
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    return ids.reshape(-1).astype(int), corners.reshape(-1, 2).astype(np.float64)


def capture_cam(det, frames, still_px):
    """Board in the frames of one camera -> (ids, median uv, sensor depth m, spread px) or (None, why)."""
    found = [d for d in (detect(det, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) for _, bgr, _ in frames) if d]
    if len(found) < max(3, len(frames) // 2 + 1):
        return None, f"board in {len(found)}/{len(frames)} frames"
    ids = found[0][0]
    for i, _ in found[1:]:
        ids = np.intersect1d(ids, i)
    if len(ids) < MIN_CORNERS:
        return None, "corners not stable across frames"
    uvs = np.stack([uv[[list(i).index(k) for k in ids]] for i, uv in found])
    uv = np.median(uvs, 0)
    spread = float(np.max(np.linalg.norm(uvs - uv, axis=2)))
    if spread > still_px:
        return None, f"board moved ({spread:.1f} px)"
    z = np.nanmedian(np.stack([live.depth_at(d, uv) for _, _, d in frames]), 0)
    return (ids, uv, z, spread), None


def solve_all(captures, K, dist, spec, depth_min_span=None):
    """Joint solve from the captures (captures[0] = flat). Returns dict with T_world_cam, rms, checks, depth."""
    obj_all = solve.make_board(spec).getChessboardCorners().astype(np.float64)
    T_flat = solve.t_world_board(spec)
    cams = list(K)
    flat = captures[0]["cams"]
    missing = [c for c in cams if c not in flat]
    if missing:
        raise ValueError(f"the flat capture is not seen by {missing}")
    T_world_cam0 = {c: T_flat @ solve.inv(np.array(flat[c]["T_cam_board"])) for c in cams}
    obs, T_world_board0, pairs = [], {}, []
    for k, cap in enumerate(captures):
        seen = cap["cams"]
        if k > 0:
            c0 = next(iter(seen))
            T_world_board0[k] = T_world_cam0[c0] @ np.array(seen[c0]["T_cam_board"])
        for c, v in seen.items():
            obs.append((k, c, np.array(v["ids"]), np.array(v["uv"])))
        if len(cams) >= 2 and all(c in seen for c in cams[:2]):
            pairs.append(tuple((np.array(seen[c]["ids"]), np.array(seen[c]["uv"])) for c in cams[:2]))
    T_world_cam, T_world_board, rms = solve.refine_board(K, dist, obs, T_world_cam0, T_world_board0, {0},
                                                         obj_all, T_flat)
    out = {"T_world_cam": T_world_cam, "rms": rms, "n_obs": {c: sum(1 for o in obs if o[1] == c) for c in cams},
           "checks": {}, "depth": {}}
    if len(cams) >= 2:
        out["checks"]["baseline_m"] = round(float(np.linalg.norm(T_world_cam[cams[0]][:3, 3]
                                                                 - T_world_cam[cams[1]][:3, 3])), 4)
        out["checks"]["triangulation"] = solve.triangulation_check(K, dist, T_world_cam, pairs, spec)
        out["checks"]["n_both_cameras"] = len(pairs)
    if depth_min_span is not None:
        for c in cams:
            T_cw = solve.inv(T_world_cam[c])
            zt, zs = [], []
            for k, cap in enumerate(captures):
                v = cap["cams"].get(c)
                if v is None:
                    continue
                P = solve.transform(T_cw @ T_world_board.get(k, T_flat), obj_all[np.array(v["ids"])])
                zt.append(P[:, 2])
                zs.append(np.array(v["z_sensor"], dtype=float))
            zt, zs = np.concatenate(zt), np.concatenate(zs)
            ok = np.isfinite(zs)
            out["depth"][c] = solve.fit_depth_correction(zt[ok], zs[ok], depth_min_span)
    return out


def print_solution(sol):
    for c, r in sol["rms"].items():
        print(f"  {c}: reprojection RMS {r:.2f} px over {sol['n_obs'][c]} captures, position in world "
              f"{np.round(sol['T_world_cam'][c][:3, 3], 3).tolist()} m")
    tri = sol["checks"].get("triangulation")
    if tri:
        print(f"  cross-camera: neighbouring corners triangulated, |distance - square| mean {tri['mean_mm']} mm, "
              f"p95 {tri['p95_mm']} mm ({sol['checks']['n_both_cameras']} captures seen by both)"
              + ("  WARNING > 3 mm" if tri["mean_mm"] > 3 else ""))
    for c, corr in sol["depth"].items():
        if corr is None:
            print(f"  {c}: depth correction: too few corners with sensor depth, none stored")
        else:
            print(f"  {c}: depth correction {corr['model']}: a={corr['a']:.4f} b={corr['b']:.4f}/m over "
                  f"{corr['z_range_m'][0]}-{corr['z_range_m'][1]} m; median |err| {corr['err_mm']['before']} -> "
                  f"{corr['err_mm']['after']} mm")


def result_json(sol, session, run_name):
    return {
        "world": "table frame: ChArUco board flat on the table at the first capture; origin = top-left chessboard "
                 "corner, x along the rows, y towards the board's top edge, z up; metres",
        "board": session["board"],
        "clip": run_name,
        "cameras": {c: {"T_world_cam": sol["T_world_cam"][c].tolist(), "K": session["cameras"][c]["K"],
                        "dist": session["cameras"][c]["dist"], "size": list(live.SIZE),
                        "lens": session["cameras"][c].get("lens"),
                        "focal_scale": session["cameras"][c].get("focal_scale", 1.0),
                        "mxid": session["cameras"][c]["mxid"], "rms_px": round(sol["rms"][c], 3),
                        "n_obs": sol["n_obs"][c], "depth_correction": sol["depth"].get(c)}
                    for c in session["cameras"]},
        "checks": sol["checks"],
    }


def finish(root, session, captures, depth_min_span, write_config):
    K = {c: np.array(v["K"]) for c, v in session["cameras"].items()}
    dist = {c: np.array(v["dist"]) for c, v in session["cameras"].items()}
    if len(captures) < 2:
        print("fewer than 2 captures: nothing solved")
        return
    print(f"\nsolving {len(captures)} captures...")
    sol = solve_all(captures, K, dist, session["board"], depth_min_span)
    print_solution(sol)
    out = result_json(sol, session, Path(root).name)
    live.write_json(Path(root) / "cam_world_calib.json", out)
    print(f"wrote {Path(root) / 'cam_world_calib.json'}")
    if not write_config:
        return
    from deploy import config as cfg
    conf = cfg.load()["cameras"]
    target = cfg.resolve(conf["cam_world_calib"])
    if live.confirm(f"overwrite the station's {target}?"):
        target.write_text(json.dumps(out, indent=1))
        print(f"wrote {target}: the hand-eye ({conf['world_base_calib']}) was solved against the old file, "
              "rerun calib-handeye")


def main():
    from kinematics import contract

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolve", metavar="RUN_DIR", help="solve a saved run again (no cameras)")
    ap.add_argument("--squares", default=f"{BOARD['squares_x']}x{BOARD['squares_y']}", help="XxY, OpenCV order")
    ap.add_argument("--square-mm", type=float, default=BOARD["square_mm"], help="MEASURED square size of the print")
    ap.add_argument("--marker-mm", type=float, default=BOARD["marker_mm"])
    ap.add_argument("--dictionary", default=BOARD["dictionary"])
    ap.add_argument("--board-z-mm", type=float, default=BOARD["z_mm"],
                    help="board surface height above the table at the flat capture, so world z = 0 is the table")
    ap.add_argument("--frames", type=int, default=5, help="frames per camera per capture")
    ap.add_argument("--still-px", type=float, default=1.0, help="max corner movement within a capture")
    ap.add_argument("--depth-min-span", type=float, default=0.15)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    if args.resolve:
        root = Path(args.resolve)
        session = json.loads((root / "session.json").read_text())
        captures = json.loads((root / "captures.json").read_text())
        finish(root, session, captures, args.depth_min_span, write_config=True)
        return

    sx, sy = (int(v) for v in args.squares.lower().split("x"))
    spec = {"squares_x": sx, "squares_y": sy, "square_mm": args.square_mm, "marker_mm": args.marker_mm,
            "dictionary": args.dictionary, "z_mm": args.board_z_mm}
    if spec["marker_mm"] >= spec["square_mm"]:
        sys.exit("the marker must be smaller than the square")
    board = solve.make_board(spec)
    det = cv2.aruco.CharucoDetector(board)
    obj_all = board.getChessboardCorners().astype(np.float64)

    print(f"opening {list(contract.CAMERAS)} at {live.SIZE[0]}x{live.SIZE[1]} (stop oak_node first)")
    cams = live.open_cameras(contract.CAMERAS, args.fps)
    root = live.run_dir("cams")
    session = {"board": spec, "frames_per_capture": args.frames, "still_px": args.still_px,
               "cameras": {n: {"mxid": c.mxid, "K": c.K.tolist(), "dist": c.dist.tolist(), "lens": c.cam.lens,
                               "focal_scale": c.cam.focal_scale} for n, c in cams.items()}}
    live.write_json(root / "session.json", session)
    K = {n: c.K for n, c in cams.items()}
    dist = {n: c.dist for n, c in cams.items()}
    captures = []
    prev = {}
    print(f"run folder {root}\nFIRST capture: board flat on the table, seen by every camera.\n"
          "Keys (preview window, or the terminal + Enter): ENTER capture | d delete last | q solve and finish")

    def capture():
        t0 = time.time()
        try:
            grabbed = {n: c.collect(t0, args.frames) for n, c in cams.items()}
        except RuntimeError as e:
            return print(f"  not captured: {e}")
        entry, why = {"cams": {}}, {}
        for n, frames in grabbed.items():
            r, err = capture_cam(det, frames, args.still_px)
            if r is None:
                why[n] = err
                continue
            ids, uv, z, spread = r
            r = solve.pnp(obj_all[ids], uv, K[n], dist[n], cv2.SOLVEPNP_IPPE)
            if r is None:
                why[n] = "PnP failed"
                continue
            T, rms = r
            entry["cams"][n] = {"ids": ids.tolist(), "uv": uv.round(3).tolist(),
                                "z_sensor": [None if not np.isfinite(v) else round(float(v), 4) for v in z],
                                "T_cam_board": T.tolist(), "pnp_rms_px": round(rms, 3), "spread_px": round(spread, 2)}
        moved = [f"{n}: {w}" for n, w in why.items() if "moved" in w]
        if moved:
            return print(f"  not captured: {'; '.join(moved)}; hold the board still")
        if not captures and why:
            return print(f"  not captured: the flat capture must be seen by every camera ({why})")
        if not entry["cams"]:
            return print(f"  not captured: no camera sees the board ({why})")
        k = len(captures)
        entry["flat"] = k == 0
        captures.append(entry)
        for n, frames in grabbed.items():
            cv2.imwrite(str(root / f"p{k:02d}_{n}.jpg"), frames[0][1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        live.write_json(root / "captures.json", captures)
        seen = ", ".join(f"{n} {len(v['ids'])} corners, PnP {v['pnp_rms_px']:.2f} px, depth "
                         f"{np.nanmedian([np.nan if z is None else z for z in v['z_sensor']]):.2f} m"
                         for n, v in entry["cams"].items())
        print(f"  capture {k:02d}{' (flat)' if k == 0 else ''}: {seen}"
              + (f"; not seen by {list(why)}" if why else ""))
        if len(captures) >= 3:
            try:
                print_solution(solve_all(captures, K, dist, spec))
            except Exception as e:  # noqa: BLE001
                print(f"  quick solve failed: {e}")

    try:
        while True:
            tiles = []
            for n, c in cams.items():
                f = c.latest()
                if f is None:
                    tiles.append(np.zeros((live.SIZE[1] // 2, live.SIZE[0] // 2, 3), np.uint8))
                    continue
                bgr = f[1]
                d = detect(det, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                img = cv2.resize(bgr, (live.SIZE[0] // 2, live.SIZE[1] // 2))
                text = f"{n}: no board"
                if d is not None:
                    ids, uv = d
                    for u, v in uv / 2:
                        cv2.circle(img, (int(u), int(v)), 4, (0, 255, 0), -1)
                    text = f"{n}: {len(ids)} corners"
                    if n in prev:
                        common, i0, i1 = np.intersect1d(prev[n][0], ids, return_indices=True)
                        if len(common):
                            mv = float(np.max(np.linalg.norm(prev[n][1][i0] - uv[i1], axis=1)))
                            text += "  still" if mv <= args.still_px else f"  moving {mv:.1f} px"
                    prev[n] = d
                else:
                    prev.pop(n, None)
                cv2.putText(img, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(img)
            status = f"captures {len(captures)}" + ("  (next: FLAT on the table)" if not captures else "")
            view = np.hstack(tiles)
            cv2.putText(view, status, (15, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
                        cv2.LINE_AA)
            cv2.imshow("calibrate cams", view)
            key = live.read_key()
            if key == "capture":
                print(f"capturing {len(captures):02d}...", flush=True)
                capture()
            elif key == "delete":
                if captures:
                    captures.pop()
                    live.write_json(root / "captures.json", captures)
                    print(f"  deleted capture {len(captures):02d} ({len(captures)} left)")
            elif key == "quit":
                break
    finally:
        cv2.destroyAllWindows()
        live.close_cameras(cams)
    finish(root, session, captures, args.depth_min_span, write_config=True)


if __name__ == "__main__":
    main()
