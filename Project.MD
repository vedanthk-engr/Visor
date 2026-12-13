The challenge.
Build an autonomous robotic sorting system that uses a learned world model to pick up red, green and blue cubes and place each cube into the matching colored bin. Collect demonstrations with a leader and follower setup using LeRobot or an approved equivalent. The system must observe the current scene, predict relevant consequences of candidate actions, execute a short action segment, observe again and continue until sorting is complete. A world model must learn how task relevant state changes over time, conditioned on candidate robot actions — a simulator alone, a language model giving instructions, or color detection with fixed trajectories does not satisfy this requirement. Cube and bin order must be inferred from observations rather than a memorized left to right sequence.

Who it helps
Teams building physical AI systems: robotics and machine learning developers, hardware integrators and evaluators working with leader follower arm setups, cameras and real world sorting workspaces.
Your challenge
An autonomous physical demonstration, a trained world model or adapted checkpoint, future prediction evidence, logs showing how predictions affect action choice, and held out evaluation results across randomized layouts, lighting, surface and base relocation changes.

What to build.
Required features

1. 01
LeRobot leader and follower setup
One securely mounted follower arm and one leader arm for demonstrations; equivalent approved hardware is acceptable. The leader records demonstrations through teleoperation and the follower executes autonomously during judged trials.
2. 02
Trained world model
Learn action conditioned transitions in visual latent or object state space, or adapt an approved pretrained world action model. Predictions must influence planning, action ranking, policy improvement or runtime action generation.
3. 03
Planner and control
Candidate action generation, predicted outcome scoring, bounded execution and replanning. IK, collision checks and safety limits may support execution.
4. 04
Logging
Episode records, action timestamps, predictions, chosen actions, actual outcomes, failures and checkpoint identity.
5. 05
Generalization trials
25 scored trials across randomized cube and bin layouts, lighting variation, changed tabletop appearance, base relocation and combined changes — every scene must remain mechanically reachable and visually solvable.
6. 06
World model ablation
Run 10 separate paired scenes using the full system and a prediction disabled baseline under the same action budget; report all outcomes.

ptional ideas

1. Wrist or RGB D camera
A second camera view is optional, provided all teams have equivalent access for scoring.
2. Pretrained world action models
ACT and SmolVLA may be comparison baselines or action proposal modules; adapt an approved pretrained world action model.
3. No-recalibration award
A stricter no-recalibration protocol can be scored separately rather than mixing protocols.

Typical workflow
Collect 60 to 120 demonstrations with the leader arm across varied layouts → train the world model on action conditioned transitions → at runtime, observe the scene → sample candidate gripper motions → score predicted grasp and placement progress along with collision risk → execute the first short segment → observe again and replan until all three cubes are sorted.

Show it working.

1. 01
Autonomous physical demonstration
The trained world model or adapted checkpoint driving autonomous sorting of three colored cubes into matching bins.
2. 02
Future prediction evidence
Compare at least two candidate actions from the same observation and show that the predicted outcomes differ meaningfully; include both correct and incorrect predictions.
3. 03
Held out evaluation results
Per-condition cube accuracy and full task success, completion time, retry count, emergency stops and planning latency.
4. 04
World model ablation
10 paired scenes comparing the full system with a prediction disabled baseline; report all outcomes even if the world model does not improve success.
5. 05
Training evidence
The objective, action representation, normalization, prediction horizon, parameter count and held out future prediction evaluation.

What success looks like.
01
Autonomous sorting — 25
25 × standard scene full task success fraction.
02
Generalization — 25
25 × mean full task success fraction over the changed conditions.
03
World model use — 25
Prediction quality 10, traceable effect on action choice 10, honest paired ablation 5.
04
Engineering and reproducibility — 15
Runnable code 5, data and configs 5, latency and failure logs 5.
05
Technical explanation — 10
Architecture and results 5, limitations and failure analysis 5.
Scope & constraints
Build within the brief.
In scope
Physical world model based sorting of red, green and blue cubes with a LeRobot leader follower setup, generalization trials and honest paired ablations.
Out of scope
Training a large foundation model from scratch; a video prediction demo without robot control; fixed movement replays; standalone ACT or SmolVLA policies.
Dataset budget
Start with 60 to 120 complete sorting episodes across varied layouts, including grasp failures and recovery attempts with explicit outcome labels; split by full episode and scene configuration so adjacent frames never cross training and test sets.
Technical & safety requirements
World model requirement
The transition function must be learned and evaluated; a detector followed only by analytic IK and hardcoded rules is a useful baseline but does not meet the requirement. Fixed low level safety controllers are allowed.
Autonomy only
No leader control, manual scene assistance or hidden remote operator is allowed during scored trials.
Freeze before scoring
Weights and code are frozen before the 25 scored trials; no gradient updates or new demonstrations are allowed after the scoring freeze.
Physical safety
Only trained operators may power or remount the arm; conservative speed and force limits, an accessible stop mechanism and a clear exclusion zone are required.
Resources & help
Useful before you start.
01
LeRobot
The Hugging Face robotics software ecosystem — policies, datasets and hardware integrations.
02
SO 101 documentation
Leader and follower reference hardware, assembly and setup.
03
Agentic world action models
Research reference for predictive world action modeling with agentic planning.
04
Pinned stack
LeRobot, Python, PyTorch, OpenCV and dataset tools pinned for the event, plus a custom world model adapter if needed. 