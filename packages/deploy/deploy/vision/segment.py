"""Grounding DINO box + SAM 2 mask per prompt on one frame (torch; pixi `vision` feature).

The logic of aina/segment.py (boxes_grounding_dino, masks_sam2), with the models loaded once. SAM 2 backends:
"transformers" (facebook/sam2.1-hiera-large through transformers: no extra dependency, downloaded once to the HF
cache) or "ultralytics" (the offline pipeline's sam2.1_l.pt; ultralytics pulls in pip opencv, which clashes with
pixi's conda opencv, so only use it in the uv env).
"""
import numpy as np
import torch


class Segmenter:
    def __init__(self, device="cuda", dino_model="IDEA-Research/grounding-dino-base", sam_backend="transformers",
                 sam_model="facebook/sam2.1-hiera-large", box_thr=0.25, max_area=None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.box_thr, self.max_area = box_thr, max_area
        self.dino_proc = AutoProcessor.from_pretrained(dino_model)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model).to(self.device).eval()
        self.sam_backend, self.sam_model = sam_backend, sam_model
        if sam_backend == "transformers":
            from transformers import Sam2Model, Sam2Processor
            self.sam_proc = Sam2Processor.from_pretrained(sam_model)
            self.sam = Sam2Model.from_pretrained(sam_model).to(self.device).eval()
        elif sam_backend == "ultralytics":
            from ultralytics import SAM
            self.sam = SAM(sam_model)
        else:
            raise ValueError(f"sam_backend must be transformers or ultralytics, got {sam_backend!r}")
        self.last_boxes = []

    @torch.no_grad()
    def boxes(self, rgb, prompts):
        """Best-scoring box per prompt ([x1, y1, x2, y2] or None), skipping boxes larger than max_area
        (fraction of the image: a hand over the box can make Grounding DINO box the whole table)."""
        from PIL import Image

        img = Image.fromarray(rgb)
        out_boxes = []
        for p in prompts:
            text = p.lower().strip().rstrip(".") + "."
            inp = self.dino_proc(images=img, text=text, return_tensors="pt").to(self.device)
            out = self.dino(**inp)
            try:
                res = self.dino_proc.post_process_grounded_object_detection(
                    out, inp.input_ids, threshold=self.box_thr, target_sizes=[img.size[::-1]])[0]
            except TypeError:  # older transformers
                res = self.dino_proc.post_process_grounded_object_detection(
                    out, inp.input_ids, box_threshold=self.box_thr, target_sizes=[img.size[::-1]])[0]
            scores, cand = res["scores"].cpu().numpy(), res["boxes"].cpu().numpy()
            if self.max_area is not None and len(cand):
                area = (cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1]) / (img.size[0] * img.size[1])
                scores, cand = scores[area <= self.max_area], cand[area <= self.max_area]
            out_boxes.append(cand[int(scores.argmax())].tolist() if len(scores) else None)
        return out_boxes

    @torch.no_grad()
    def masks(self, rgb, boxes):
        """One (H,W) bool mask per box (None stays None)."""
        h, w = rgb.shape[:2]
        idx = [i for i, b in enumerate(boxes) if b is not None]
        out = [None] * len(boxes)
        if not idx:
            return out
        bb = [boxes[i] for i in idx]
        if self.sam_backend == "transformers":
            from PIL import Image
            inp = self.sam_proc(images=Image.fromarray(rgb), input_boxes=[bb], return_tensors="pt").to(self.device)
            res = self.sam(**inp, multimask_output=False)
            m = self.sam_proc.post_process_masks(res.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
            m = m.numpy().reshape(len(bb), -1, h, w)[:, 0] > 0
        else:
            import cv2
            r = self.sam(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), bboxes=bb, verbose=False)[0]
            m = np.zeros((len(bb), h, w), bool) if r.masks is None else r.masks.data.cpu().numpy() > 0
            if m.shape[1:] != (h, w):
                m = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
        for i, mi in zip(idx, m):
            out[i] = mi if mi.any() else None
        return out

    def segment(self, rgb, prompts):
        """[mask (H,W) bool or None per prompt]: the StreamingObjectTracker segmenter interface."""
        self.last_boxes = self.boxes(rgb, prompts)
        return self.masks(rgb, self.last_boxes)
