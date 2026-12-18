# Input

Four windows cut from held-out episodes of two ALOHA static teleoperation sets (`lerobot/aloha_static_coffee` and `lerobot/aloha_static_screw_driver`), released with Mobile ALOHA under the MIT licence, Copyright (c) 2024 Zipeng Fu; the notice is reproduced in the entry's `LICENSE`. No episode used here reached training. Each `.npz` holds:

- `state` `(8, 14)` float32: the joint-position history the policy reads: 8 samples at 50 Hz, radians, oldest first, the commanded arm in dims 0:7 and the second arm of the rig in dims 7:14
- `action_future` `(16, 7)` float32: the 16 joint commands the operator sent next, the reference a generated chunk is scored against
- `cond` `(8, 20)` float32: the same history through the front end, the tensor the UNet takes
- `description`, `task`, `arm`, `episode`, `frame`, `fps`, `source`

- `coffee_left.npz`: coffee task, left arm, episode 27: mid-reach with the gripper closing.
- `coffee_right.npz`: coffee task, right arm, episode 32: the second arm commanded while the left holds the mug.
- `screwdriver_left.npz`: screwdriver task, left arm, episode 28: slower and more constrained than the coffee task.
- `screwdriver_right.npz`: screwdriver task, right arm, episode 36: presenting the screwdriver, wrist joints doing most of the work.

Each window is the one in its episode whose do-nothing error (holding the last observed pose for all 16 steps) is closest to the average do-nothing error over the whole held-out set for that task and arm, so all four are windows of typical difficulty and the choice never consults the policy.

Four different recordings: two tasks, four episodes, both arms. `demo.py <name>.npz` conditions the policy on `state`, generates a 16-step chunk, and prints its first waypoints and its mean step-to-step change. `action_future` holds the recorded actions that followed, for comparing the chunk against.
