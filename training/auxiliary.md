# Optional supervision

Both weights default to zero. Use the modular trainer with --schedule-steps.
For a local integration check, add --state-weight 0.1 to either level.
For Level 1 only, add --consistency-weight 0.05 --teacher PATH_TO_LEVEL_0_LATEST_PT.
These values are test settings. Keep the teacher file unchanged when resuming.
Use --compare-rollout with the evaluator when both checkpoints share a run directory.
The evaluator compares against that directory's Level 0, which may differ from an external teacher.

## State map

All slices are zero-based and exclude their upper endpoint.
robosuite stores time, nq positions, then nv velocities.
The following widths match the local Panda simulator. Object names follow simulator order.

| Task | nq | nv | Scene joints after robot |
|---|---:|---:|---|
| Door | 11 | 11 | hinge, latch |
| Lift | 16 | 15 | cube |
| Stack | 23 | 21 | two cubes |
| NutAssemblySquare | 23 | 21 | square, round |
| PickPlace variants | 37 | 33 | milk, bread, cereal, can |
| Wipe | 7 | 7 | none |

The first seven positions are arm joints, followed by two fingers except for Wipe.
The velocity block starts at 1+nq. Each free object has 7 position and 6 velocity
values. Door joints each have one of each. Scene values are excluded from supervision.
RoboCasa uses arm angles [0:7], rates [7:14], finger positions [14:16],
rates [16:18], end-effector XYZ [18:21] and a rotation matrix [21:30].

The head predicts signed joint displacement from pooled visual tokens.
Use observation_state[end-1] minus input_state[start] for a horizon of 1 or 8.
Smooth L1 uses fixed scales of 0.1 radians and 0.01 meters. Wipe masks both fingers.
Only training targets and validation metrics read simulator states.

## Consistency

A frozen Level 0 teacher rolls forward eight times from the same starting features.
Only examples where the teacher beats Level 1 on recorded endpoint MSE contribute
to the extra loss. The mean includes zeros for rejected examples. Recorded future
features remain the primary target. Compare against an otherwise identical run
with both auxiliary weights zero before claiming improvement.
