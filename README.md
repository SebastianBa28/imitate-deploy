# imitate_aria

Robot station for an imitation-learning policy trained on human demonstrations (Meta Project Aria Gen2 glasses):
an ORCA v2 right hand on a Franka Panda, a Luxonis OAK-D Pro camera, a live object tracker and a dashboard.

- `packages/deploy/`: ROS 2 nodes, policy runner and the dashboard server (pixi env). Start here:
  [packages/deploy/README.md](packages/deploy/README.md).
- `packages/dashboard/web/`: the dashboard page (static, served by the station).
- `packages/kinematics/`: robot spec and kinematics shared by the nodes (joint order and limits, topic names,
  ORCA FK/IK, hand keypoints, Panda FK), numpy only.

Recording, post-processing and training live on other branches (`aina`, `in-scene`, `imitation_learning_force`);
calibration tools on `debug`.
