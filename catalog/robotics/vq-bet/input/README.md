# Input

Four bundled demonstrations, generated for this catalog entry by the model's scripted task generator. No teleop recordings. No external corpus is drawn on and none is redistributed here, so the files carry the catalog's own licence (MIT, in the entry's `LICENSE`).

Each `.npz` holds a 64-step `obs` array shaped (64, 20) in the observation layout the transformer was trained on (end-effector position (0:3), orientation rpy (3:6), gripper opening (6), linear velocity (7:10), angular velocity (10:13), object position (13:16), goal position (16:19), phase progress (19)) the demonstrated actions as `action_target` (64, 7), and a `description` string.

- `pick_block.npz`: reach above the block, descend, close the gripper, lift (demo default).
- `push_block.npz`: reach beside the block, slide it to the goal, retreat.
- `stack.npz`: pick block A, lift, traverse to block B, place, release.
- `free_motion.npz`: free-space Lissajous sweep, gripper parked half open.

`demo.py <name>.npz` runs the transformer over the demonstration as consecutive 8-step windows and compares its actions with that clip's own `action_target`. A missing or mis-shaped file raises a clear error.
