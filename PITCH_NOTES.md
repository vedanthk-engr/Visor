# V.I.S.O.R. v5: pitch notes

Numbers come from `results/v5/`. The v4, v3, v2 and v1 notes follow unchanged below. **If real trials exist, use their numbers
first** and say "simulation" with every number from this page.

## 2-minute pitch

**[Theatre on the big screen, arm visible]**

Most sorting robots react. See a red cube, go to the red bin. Ours asks a question before every move: *what will happen if I do this?*

This is V.I.S.O.R. At each decision it considers about 75 possible moves. A world model we trained predicts where every cube will end up
after each one, and how likely a grasp, a collision or a drop is. The thin lines are futures it considered. The bright one is the future
it chose.

It carries out less than half a second of that move, looks again, and compares what happened with what it predicted. If they disagree, it
slows down and replans.

**[What-If page: pick a rejected move and play it]**

You don't have to trust the drawing. Here's a move the robot rejected, played out in simulation from the same moment. The ring is what the
model imagined. The dot is what the physics did.

**[Results page]**

Does the prediction matter? We ran the same ten scenes twice, with the same way of generating moves and the same step budget. With
prediction: ten out of ten sorted. Without it: zero. **[Pause two seconds]**

We then froze the code and the model, and ran 50 new simulated scenes once, with changed layouts, lighting, tables and base positions. It
sorted all 50.

**[Real arm (watch): move the arm by hand, torque off, one hand near the power switch. The app's E-STOP does not act on the arm here.]**

Those numbers are from simulation. We haven't shown autonomous sorting on the real arm yet. What works on it today is the live link: move
the arm by hand, and its digital twin follows while the world model plans from the arm's real pose, with virtual cubes.

One thing we'll say before you ask: a good hand-written script also sorts those 50 scenes. We tested it. But a script can't tell you what
it expected, why it chose a move, or that its prediction was wrong. V.I.S.O.R. can, for every decision, and it's all in the logs.

**See the outcome before you make the move.**

### If the real arm has sorted a scene by then

Replace the real-arm paragraph with: "Those numbers are from simulation. On the real arm, it has sorted __ of __ scenes so far, and here is
every attempt."

### 20-second version

V.I.S.O.R. is a robot arm that imagines about 75 moves, predicts the result of each, makes the best one, then checks whether it was right.
In simulation, it sorts ten of ten scenes with prediction and zero without. It can also show you why it made every move.

### Backup

If the live demo stalls for 10 seconds, switch to `outputs/demo_v5_theatre.mp4` or `outputs/demo_v5_whatif.mp4` and keep talking.

## 30 questions

### The world model

1. **What exactly is the world model?** Five small networks with 287,552 parameters each. Input: the positions the camera
   sees, the arm's joints and one candidate move of 0.8 s. Output: where everything will be after 0.4 and 0.8 s, which cube is held or
   sorted, and the chance of a grasp, a placement, a collision and a drop.
2. **How do the predictions influence the action?** They are the score. Each candidate is ranked by its predicted progress and
   events, minus a penalty where the five networks disagree. The app shows the terms for every decision.
3. **Prove that it matters.** Same scenes, same candidates, same number of steps: 10 of 10 with prediction, 0 of 10 with a
   random choice (p = 0.002).
4. **Random is a weak opponent, isn't it?** Yes. It shows that the candidates do not solve the task by themselves. The strong
   opponent is the scripted controller, and against that one we tie.
5. **Some of your candidates come from a script. Is this not a scripted robot?** The script suggests one move and gets a fixed bonus
   of 0.5 points. On validation the planner takes the suggestion in about 71 % of decisions and overrides it in about 29 %. In v3 we
   removed the script altogether: 83 of 84 validation scenes were still sorted. The script saves search; it does not decide.
6. **Do you beat the scripted controller?** No. In the test both sorted 50 of 50 finale scenes. Over all 114 scenes per mode, v5 sorted 112 and 113 and the scripted controller 114 and 113. None of the differences is larger than chance.
7. **Then why use a world model?** It says in advance what should happen, so it can notice when something else does. It gives a
   reason for each choice. And nobody has to write a new rule for a new situation. On three cubes and three bins, that does
   not show up as a higher score.
8. **How good are the predictions?** On held-out episodes, a moving cube is on average 12 mm (one camera) or 17 mm (two cameras) from its predicted place
   after 0.8 s. The same cubes move 66 to 69 mm in that time. The report shows correct and wrong examples for the same picture.
9. **What does it predict badly?** Collisions and drops, in absolute numbers. It ranks risky moves above safe ones (AUROC about 0.95), but
   a rule that forbids moves above a risk limit cost scenes or never fired, so it is off.
10. **What is a "surprise"?** The cube is not where the model expected it, by more than a limit set beforehand per phase. The robot
    drops the plan, looks again, and makes the next moves at half speed.
11. **Is it trained on our scenes?** No. Training, validation, practice, test and real trials use separate number ranges. A program
    keeps the register and refuses a test scene to every other tool.
12. **Did more training help?** Not in the score. Six candidates per camera mode predicted better (for example 17 to 14 mm) and all twelve sorted fewer of the 144
    validation scenes than the model in use (at most 136 against 139). By our own rule none was taken over. Part of the reason may be that the
    planner was tuned together with the old model.
13. **Why not a video model or a language model?** Positions are what the decision needs. They are cheap enough to compare 80 futures
    in about 40 ms on a laptop processor. No language model is involved anywhere.

### The real arm

14. **Has it run on a real arm?** Before the finale, no. Everything up to 22 December is simulation or Mock hardware. The Judge page
    marks every session as SIM, MOCK or REAL, and those never mix in a table.
15. **What is the Mock rig?** A second, hidden simulation behind the same interface as the servos. It has wrong calibration, play in the
    joints, delays, other friction and dropped pictures. It checks the software path. It does not prove anything about the real table.
16. **How do you cross from simulation to the real arm?** In steps: calibrate cameras, table, base and joints; shadow mode with
    torque off; 30 % speed; full speed after three clean episodes; about 60 recorded episodes; a short fine-tune.
17. **What if the fine-tune makes it worse?** It is thrown away. A new model is used only if it predicts held-out real episodes better
    *and* does no worse in closed loop. In the Mock rehearsal one of two was rejected because it touched the bins more.
18. **What do you expect to break first?** Reading colours under the hall lights, and play in the joints near the bin walls. Both have a
    calibration step and an entry in the failure playbook.
19. **Where is the leader arm?** We were told verbally that it is not needed, and we do not use one. The data comes from the planner and
    the scripted controller moving the arm themselves. Nobody steers the arm in a trial.
20. **What if the base is moved?** The arm wiggles its wrist for a few seconds at the start of each episode, and the camera finds the base
    from that. In the test: 5/5 and 5/5 scenes (two cameras and one).

### Two cameras

21. **Why two cameras?** The overhead camera sees the table; the wrist camera sees the last centimetres of a grasp and where a cube will
    land before the jaws open.
22. **Does the second camera improve the score?** Not measurably. Both sorted 50 of 50 finale scenes and 23 of 24 disturbed ones; two cameras were a little faster (17.9 against 19.3 s). We also wrote harder close-look scenes to find a difference,
    and there both sorted 29/30 and 30/30.
23. **What happens if the wrist camera fails?** The robot notices after about 0.5 s without a new picture and goes on with the
    overhead camera and the models for one camera. In the test: 5/5 scenes finished, noticed after 500 to 800 ms.
24. **What if other teams have one camera only?** `--camera-mode overhead_only` is a complete system with its own test results.

### Safety

25. **How do you stop it?** Keyboard, a red button in the app, a foot pedal, a mushroom button on its own board, and the power switch. If
    the button's cable is cut, the arm stops too.
26. **Does it always see a hand?** No. In simulated tests it noticed 227 of 232 hands and 93 % of single pictures; our target was 95 %.
    Black gloves and very light skin are the weak cases. That is why there is also tape on the table and a person at the button.
27. **Do "emergency stops" in your table mean somebody pressed the button?** We count three things separately: stops by a person, automatic hard
    stops, and short holds by the safety layer. v4's table mixed them, and we corrected that.
28. **Does the model decide what is safe?** No. A fixed filter limits joints, speed, acceleration and workspace for every command,
    whatever the planner wants.

### Honesty

29. **What went wrong while building this?** The hand detector took the arm's own shadow for a hand and stopped 12 of 41 Mock
    episodes. We had already written that it had no false alarms. We found it because the Mock rehearsal scored lower than the simulation,
    fixed it, and corrected the text. The pause between moves is another miss: The pause between moves misses its target of 50 ms: 95 % are shorter than 79 ms (two cameras) and 67 ms (one). About 84 % of the hand-overs have no pause at all.
30. **What would you do with another month?** Real pictures first: record, label, retrain perception and the model on them. Then a task that
    rules handle badly, such as stacking or unknown objects, where a world model should finally pay off in the score.

---

# V.I.S.O.R. v4: pitch notes

Numbers come from `results/v4/`. The v3, v2 and v1 notes follow unchanged below.

## 2-minute pitch

Most robots that sort things follow rules: see a red cube, go to the red bin. V.I.S.O.R. asks a different question before every
move: *what would happen if I did this?*

[Live scene, Overhead + Wrist.] Every 0.4 seconds it considers about 80 moves. A learned world model predicts where the cubes will
be after each one and how likely a grasp, a place or a drop is. The faint arm is the future it picked; the panel says why.

v4 sees the way the real kit will: a plain webcam above the table, no depth, and a small camera on the gripper. [Point at the wrist
picture.] The wrist camera measures how far the cube sits from the jaws and checks, before the jaws open, that the cube will land
inside the bin. When the overhead camera cannot see a cube, the wrist camera finds it: 94 % of such cubes, and their position error
drops from 22 to 3 mm.

[Unplug the wrist camera on the Hardware page.] If that camera fails, V.I.S.O.R. notices within a decision, switches to the overhead
camera and its own one-camera models, and keeps working. In the test it finished all five such scenes.

Does it work? We froze both modes and tested them once on scenes nobody had used. Both sorted all 25 unseen scenes and all 18 scenes that
need a close look: cubes on rims, in corners, touching, a hand over the table. If we switch the prediction off, it sorts none.

What we will not claim: the two camera modes tie on this test, and so does a good hand-written rule. The world model gives what rules do
not: an expectation that can be checked, and a reason for every move.

## v4 questions

1. **Why two camera modes?** The kit has a webcam and a wrist camera, and the rules of a competition, a broken cable or a bad mount
   can take the wrist camera away. Each mode has its own trained, validated and frozen models, so either one is a complete system, and
   the switch between them is automatic and visible.
2. **What does the wrist camera change?** On the test, nothing in the score: both modes sorted 25/25 unseen and 18/18 close-look scenes,
   and 22 and 23 of 24 disturbed scenes. On validation, switching each wrist use off lost scenes: fusion (176 instead of 178 of 182, and twice the
   contact), refine (175), release gate (177). It finds cubes the overhead camera cannot see (94 %) and measures a cube to about 1 mm
   from the jaws. The honest answer is that the overhead camera is already good enough for these scenes.
3. **What if the judges allow one camera?** Run `--camera-mode overhead_only`. It is not a degraded mode: it has its own models and
   sorted the same unseen and close-look scenes, and one disturbed scene more.
4. **Did the wrist camera make anything worse?** In the close-look scenes the wrist mode had more unwanted contact (769 against 297
   steps of 0.05 s), although it sorted the same scenes.
5. **Do you beat the scripted rules?** No. 25 to 25 on unseen scenes; 22 and 23 to 24 on disturbed scenes; 18 to 17 and 16 on close-look
   scenes. None of these differences is larger than chance.
6. **Did you train new models for v4?** Yes, three rounds per mode: from scratch, fine-tuned, and calibrated. They predicted better
   (0.8 s error 17 → 14 mm) but sorted fewer validation scenes, so both modes use v3's world model with the v4 planner and
   perception. We stopped by our own rule after rounds without improvement.
7. **Does the model now predict collisions?** After calibration, 90 % of real collisions are above the veto threshold at 7 % false vetoes
   (Overhead + Wrist; 79 % at 8 % with Overhead only). Used as a veto it cost scenes, so it is measured but off. The safety filter protects the arm.
8. **How fast does the fallback happen?** 0.7 to 0.8 s after the last wrist picture: it is checked once per decision. The brief asked
   for 0.5 s.
9. **Without depth, how good is the overhead camera?** Cube positions 0.36 mm mean error on simulated webcam pictures in nine conditions,
   every cube found. Real glare and printed colours are not modelled; expect worse on the real table.
10. **Has it run on a real arm?** No. Everything is simulation or Mock hardware. `HARDWARE_TODO.md` lists the steps for both cameras.

---

# V.I.S.O.R. v3: pitch notes

Numbers come from `results/v3/`. v2's and v1's notes follow unchanged below.

## 2-minute pitch

Most robots that sort things follow rules: see a red cube, go to the red bin. V.I.S.O.R. asks a different question before every
move: *what would happen if I did this?*

[Start a live scene.] Every 0.4 seconds it considers about 80 moves. A learned world model predicts where the cubes will be after each
one and how likely a grasp, a place or a drop is. The faint arm you see is the future it picked. The panel on the right says why
that one won.

Then it checks itself. [Click "Push the cube during the grasp".] The cube is not where the model said it would be. The meter turns red:
that is a surprise. The robot throws the plan away, looks again and carries on.

Does it work? We froze the system and tested it once, on 25 scenes it had never seen: new layouts, lights, tables, even a moved robot
base. It sorted all 25. Our previous version sorted 20 of the same scenes. If we switch the prediction off and let it choose at random, it
sorts none.

We also wrote a rule-based controller by hand, with the same camera processing. It sorted 24 of 25, and one scene more than us when we
disturbed the scenes on purpose. That is a tie, and we say so. What the rules don't give you is an expectation that can be checked.

A decision takes 34 milliseconds on a laptop without a graphics card. The whole path to the real SO-101 arm, with calibration, safety
limits and a slow mode that has to be earned, has been rehearsed on simulated hardware. The physical arm is the next step.

## 25 judge questions

1. **Has it run on a real arm?** No. Everything is simulation or Mock, a second simulation with hidden errors behind the real arm's
   interface. `HARDWARE_TODO.md` lists each remaining step and the value it must reach.
2. **Do you beat the scripted controller?** No, it is a tie: 25 to 24 scenes on unseen scenes, 22 to 23 under disturbance, p = 1.0 in both.
3. **Then why use a world model?** It gives an expectation that can be checked, a reason for each choice and a measure of doubt. On this
   task good rules are already nearly perfect, so the score cannot show an advantage.
4. **The scripted move is one of your proposals. Why is this not a scripted system?** We took it away on 84 validation scenes: 83 sorted with
   it, 83 without it. In the test the planner chose something else in a third of the decisions where it was available.
5. **So what is the proposal for?** Very little, it turned out. With the proposal but without its 0.5-point bonus, v3 sorted 80 of 84, which is
   within chance (p = 0.25).
6. **How do you know predictions changed the action?** With random choice among the same proposals it sorts 0 of 10 scenes instead of 10 of
   10. Every decision is also stored with the score of each proposal.
7. **Isn't random choice too weak an opponent?** Yes, it only shows that the proposals do not solve the task by themselves. The strong opponent
   is the scripted controller, and there it is a tie.
8. **What is still written by hand?** The kinds of move (reach, lower, lift, carry, release), the score weights, and a few reactions such as
   freeing a jammed gripper. The model predicts the results and the score picks the move.
9. **How accurate are the predictions?** On held-out episodes a moving cube is 10 mm off after 0.8 s, when it moved 76 mm. After 1.6 s it is
   32 mm off, so we plan only 0.8 s ahead.
10. **Were the rejected futures right too?** Yes. We executed 1,238 rejected moves from the same simulator state: 7.3 mm error, against 8.1 mm for
    chosen moves.
11. **What does the model predict badly?** Collisions and drops. It gave none of 19 real collisions a probability above 50 %, and found 13 of 27
    drops. It does rank risky moves higher, which is what the planner uses.
12. **Then how is it safe?** Safety does not depend on the model. A fixed filter limits joints, speed, acceleration and workspace for every
    command. On the real arm, load, temperature and lost-connection checks and the emergency stop are added.
13. **What is a surprise?** The cube is further from its predicted place than the limit for that phase, 17 to 36 mm. The limits were set for 5 %
    false alarms. Measured on held-out data: 4.8 % false alarms and 87 % of injected pushes found.
14. **What is the world model?** A small network that treats the gripper, each cube and each bin as an object. Five copies with 287,552 parameters
    each; their disagreement measures doubt.
15. **Why not video prediction?** Object positions are what the decision needs. They are cheap enough for 80 futures in milliseconds, and the
    errors can be read in millimetres.
16. **Does this type of model matter?** Not measurably. A simple network sorted the same 25 test scenes.
17. **Where does the training data come from?** Our own simulation. At each decision we saved the simulator, executed the chosen move and six
    others, and restored it, so the model sees what else could have happened.
18. **How do you avoid testing on training data?** Training, validation and test scenes have separate number ranges. The system was frozen in a
    commit before the test, and the test script refuses a second run.
19. **Is the gain over v2 real?** Five scenes more on the same 25, in half the time. p = 0.06, so it is likely but not proven by the usual
    5 % limit.
20. **How fast is it?** 34 ms per decision on average, 38 ms at the 95th percentile, v2 needed 154 and 291. That is the
    planner alone; with the MuJoCo viewer open beside the app the screen shows about 100 ms (start with `--no-viewer` to avoid it). One target was missed: pauses
    between moves reach 72–81 ms instead of 50.
21. **What made it faster?** Merging the five copies into one optimised graph and a faster arm-position solver. Planning the next move while the
    current one still runs also removes most stops between moves.
22. **How will you cross from simulation to reality?** Calibration of camera, table, base and joints; training with varied physics and light;
    then fine-tuning on recorded episodes, kept only if it sorts better. On Mock it did not (7 of 10 against 9), so we did not keep it.
23. **What fails most?** A cube left on a bin rim: one of three sorted, the scripted controller two of three.
24. **What did not help?** A learned estimate of the remaining work, and training on the planner's own runs: the predictions improved slightly, the
    sorting did not. Both were left out.
25. **What comes next?** The physical arm: unpowered checks, calibration, shadow mode, then slow mode. In the model, collision probabilities
    that mean what they say.

---

# V.I.S.O.R. v2 — pitch notes

**Pitch line:** *Other robots act on predictions. V.I.S.O.R. checks them — it feels its grasps, looks ahead, notices
when the world surprises it, and recalibrates itself.*

## 2-minute pitch

> **[0:00]** A sorting robot that works in its own lab breaks the day the light changes or someone bumps the table.
> V.I.S.O.R. is built around one idea: **never trust a prediction you haven't checked.**
>
> **[0:15]** Every half second it imagines about 80 possible arm motions with a learned world model (five
> object-centric transformers), executes the best, then *checks*: was the cube where it predicted? If not, a
> per-phase conformal threshold flags the surprise and it replans. It *feels* its grasps: a touch classifier on the
> servo load and jaw gap tells "holding a cube" from "jaw stuck on a bin wall". It notices when it is going in
> circles, and it recalibrates its own base by wiggling its wrist in front of the camera. *(Mission Control:
> decision inspector, prediction vs reality.)*
>
> **[0:50]** v2 brings this to the SO-101: a calibrated digital twin, the full real-arm code path (LeRobot driver,
> USB camera, hardware safety layer, shadow mode, slow mode, and normal speed unlocked only after 3 clean slow runs),
> plus a desktop Mission Control that shows every decision live. We ran it end to end on Mock hardware with hidden
> sim-to-real gaps: system identification cut tracking error by 54 %, and the robot sorted 26 of 30 cubes through the
> real code path.
>
> **[1:25]** The honest numbers: on 25 frozen test scenes it sorts 85 % of cubes, against 1 % with its predictions
> switched off. But a hand-written controller with the same perception sorts 95 %, and we say so. That is the next
> step: the decision layer, not the predictions. The arm is next: every remaining check, with commands and pass
> numbers, is in HARDWARE_TODO.

## Numbers to have ready (all from `results/v2/`)

| what | value |
|---|---|
| sim test, 25 frozen scenes | **17/25 full, 64/75 cubes (85 %)**; no prediction 1/75; scripted 71/75; flat-MLP WM 69/75; v1 decision layer 59/75 |
| with vs without prediction | +2.52 cubes/scene, CI [2.2, 2.8], p < 10⁻⁷ (25 pairs); ablation +2.2, p = 0.004 (10 pairs) |
| disturbance test, 24 scenes | 59/72 cubes (82 %); scripted 68/72; no prediction 2/72; knock, lighting change, occlusion 3/3 each; wrong bin 0/3 |
| Mock hardware, 10 episodes | 6/10 full, 26/30 cubes through the real-arm code path |
| upgrades on validation | none 6/14 → A + C + E 12/14; C (stall) alone worth +3; E: false alarms 4.6–7.3 % in every phase |
| touch classifier (A) | 95.6 % held-out; 99.1 % over 4,536 closed-jaw steps |
| sysID on Mock | tracking 6.32 → 2.89 mrad (−54 %), latency within 1.9 ms |
| perception (RGB only) | 1.5–1.6 mm cube error, 100 % detection |
| fine-tune on Mock data | +16 gripper error 26.3 → 6.0 mm |
| prediction at +16 | 14.6 mm moving-cube error (chosen), 15.6 mm (counterfactual actions) |
| latency | ~600 ms per decision on CPU (target 120 ms not met) |

## 20 judge questions

1. **Has this run on a real SO-101?** No. Everything ran in simulation or on Mock hardware, which hides a MuJoCo
   world with randomized encoder offsets, backlash, latency, friction, mass, camera pose and lighting behind the real
   driver interfaces. The real-arm scripts are the same code with `--backend real`. HARDWARE_TODO lists every check.
2. **What does "checks its predictions" mean concretely?** After each executed half-chunk, the observed cube and
   gripper positions are compared with what the model predicted 8 steps earlier. The threshold is split-conformal
   per phase (reach / grasp / carry / place) at α = 0.05, so false alarms stay at 4.6–7.3 % in every phase instead
   of 0.2–15.8 % with one pooled threshold. Above it, the robot looks again, slows down and replans.
3. **Why is the scripted controller better on the test?** It is a hand-tuned state machine for exactly this task,
   using the same perception. The world-model planner reaches its behaviour without hand-coding but loses scenes to
   decision loops near bin walls and on new layouts. We report this rather than hide the baseline.
4. **Then what does the world model buy you?** Without its predictions the same planner sorts 1 cube in 75. With
   them it sorts 64. Every candidate is scored only on its predicted outcome. The model also gives an uncertainty
   signal and the prediction the surprise check tests against, which a state machine doesn't have.
5. **Why did test success fall below validation (68 % vs 86 %)?** The upgrade set was chosen on 14 validation
   scenes. That selection overfits, and test differences from the v1 decision layer are not significant
   (p = 0.51). We froze before the test and ran it once, so this is the real number.
6. **What is the touch classifier?** A small MLP on six proprioceptive features (jaw position, jaw command, their gap, jaw velocity,
   jaw servo load, gripper height) that outputs none / cube / bin wall / table. It stops the robot believing it holds a cube
   when the jaw is actually blocked by a wall: 95.6 % held-out accuracy.
7. **What is the stall detector?** It counts repeated (action, cube) choices and no-progress windows, adds a boredom
   penalty to those candidates and forces a fresh look. It was the single most useful upgrade: 9/14 → 12/14 on
   validation.
8. **How is it safe on a real arm?** Only four scripts can talk to the motors. Each needs `--real` plus a typed
   confirmation and routes every command through RealSafety (joint limits, velocity and acceleration caps, geofence
   above the table, load and temperature holds, watchdog, e-stop). Each starts in shadow mode, which never turns
   torque on. Normal speed stays locked until 3 consecutive clean slow episodes; on Mock it was refused correctly.
9. **What is shadow mode?** The planner runs on real camera and encoder data, but commands go only to the twin in
   Mission Control. You see what it *would* do: 136–152 planned commands on Mock while the arm moved ≤ 0.026 rad.
10. **How do you close the sim-to-real gap?** Five layers: calibration (camera, ArUco table, base by wrist wiggle,
    joint check, colours), system identification of the twin (−54 % tracking error on Mock), randomization around
    the identified parameters, RGB-only perception like the real camera, and a fine-tune on real episodes in the
    same format (+16 gripper error 26 → 6 mm on Mock data).
11. **Fine-tune or residual model?** Both were tried on held-out Mock-hardware episodes. A plain 1:1 fine-tune beat
    the residual correction (gripper 6.0 vs 9.6 mm), so `train_v2.py` picks by measured error, not by preference.
12. **How do you avoid test leakage?** Seeds are separated: training < 300000, validation 850000+ / 960000+,
    tests 950000+ / 970000+. The freeze (hashes and git commit) was committed before the single test run.
    Every fix, ablation and threshold used validation seeds only.
13. **Why did the on-policy round fail?** 120 episodes of the planner's own behaviour were mostly its own loops.
    Training on them taught the model that looping is normal: 3/14. We rejected it and reverted.
14. **What happens when the bin is moved mid-episode?** The estimator tracks bins and accepts a new bin position
    only from a complete view, so an arm occluding a bin can't "move" it. Test: bin moved 2/3 full sorts, 7/9 cubes.
15. **What fails worst?** A cube that starts in the wrong bin: 0/3. Picking a cube out of a bin runs the fingers into
    the bin walls, the same reason self-reset (F) doesn't work. The fix is a side grasp or a wall-aware primitive.
16. **How fast is it?** About 600 ms per decision on a laptop CPU, far over the 120 ms target. 80 % of the time was
    IK; an IK table halves latency but cost closed-loop success, so it's off. The next step is ONNX and batched
    ensemble members.
17. **What is Mission Control?** A local desktop app: FastAPI + WebSocket at 20 Hz into a React/three.js UI in a
    pywebview window. It shows the twin with imagined futures, cameras, the decision inspector with *why* this action
    beat the runner-up, prediction vs reality, joint telemetry, the timeline, calibration and the e-stop. Recordings
    replay identically.
18. **Can it explain itself?** Every decision stores its score terms (progress, grasp, place, collision, drop,
    uncertainty, commit) against the runner-up, plus a one-line reason, e.g. "grasp over reach cube2 by +1.56:
    mostly progress (+1.89), despite commit (−0.30)".
19. **What did you not do?** No physical arm yet; D (information-gain looks), G (perception-aware model) and H
    (surprise replay) weren't built; self-reset doesn't work in bins; no retraining with sysID randomization; latency
    target missed; value head and IK table built but switched off because they didn't help.
20. **What's the first thing you'd do with the arm tomorrow?** HARDWARE_TODO steps 0–3: torque-off read test and
    joint-sign check in shadow mode, camera and table calibration, then single-joint moves in slow mode, each with a
    pass number. After that, sysID on the real arm and 60 collection episodes for the fine-tune.

---

# Appendix — v1 pitch notes (SO-ARM100 simulation prototype, unchanged)


**One-liner:** VISOR looks, imagines what each possible move would do, picks the move whose imagined future sorts the
most cubes safely, and replans the moment reality disagrees with its imagination.

## 2-minute pitch (≈ 280 words)

> **[0:00]** Sorting coloured cubes sounds trivial — until the cubes are somewhere new, the light changes, the table
> looks different, or someone moves the robot. Scripted pick-and-place breaks there. We built VISOR, a robot that
> *predicts the consequences of its own actions* and plans with those predictions.
>
> **[0:20]** Every 0.4 seconds VISOR looks through an overhead depth camera, proposes about eighty candidate 16-step
> arm motions, and runs each through a learned world model — an ensemble of five object-centric transformers that
> predicts where every cube will be, whether it gets grasped, placed, dropped, or collides. It executes the first half
> of the best-scoring motion and looks again. *(show dashboard video: coloured imagined trajectories)*
>
> **[0:45]** Nothing about the order or the bins is scripted: the sorting order emerges from which imagined future scores
> best. If the robot is moved, it wiggles its wrist, watches its own marker and recalibrates to under 1.5 mm. If the
> world surprises it — *(show surprise video: cube pushed away mid-grasp)* — the gap between prediction and reality
> crosses a calibrated threshold, it slows down, looks again and replans.
>
> **[1:10]** Results, on a frozen checkpoint and 25 never-seen test scenes: **20 of 25 fully sorted** — 5/5 standard,
> 74 % on changed layouts, lighting, surfaces, relocated bases and combinations. In a paired ablation the same system
> with predictions switched off sorted **0 of 30** cubes; with the world model, **28 of 30** (p = 0.002). Without the
> self-calibration, relocated bases fail 5/5; with it, 5/5 succeed.
>
> **[1:35]** And we're honest about the limits: a hand-written controller with the same perception does just as well
> on these scenes — the world model matches it without being hand-coded — and most remaining errors come from
> perception, not prediction. Next step: the same pipeline on a real SO-ARM100 with a leader arm for demonstrations.

## Numbers to have ready (all from `results/`)

| what | value |
|---|---|
| test generalization (frozen, 25 scenes) | 20/25 full success; standard 5/5, layout 4/5, lighting 4/5, surface 3/5, base relocation 3/3, combined 1/2 |
| paired ablation (10 scenes) | world model 9/10 full, 28/30 cubes; random-candidate baseline 0/10, 0/30; sign test p = 0.002 |
| scripted controller (same scenes) | 9/10 full, 29/30 cubes — on par with the world model |
| flat MLP world model in the planner | 6/10 full, 20/30 cubes (object-centric: 9/10) |
| self-calibration | relocated base without calibration 0/5, with 5/5; calibration error 0.1–1.3 mm |
| world model test error (moving cubes) | +8 steps 5.6 mm, +16 steps 7.8 mm, +32 (chained) 11.1 mm; "cube follows gripper" physics baseline 26.4 mm at +16 |
| event prediction AUROC | grasp 0.995, place 1.000, collision 0.968, drop 0.976 |
| counterfactual accuracy | actions never taken, executed from a snapshot: 7.9 mm (chosen actions 8.0 mm) from the true state |
| uncertainty usefulness | Spearman ρ = 0.84 between ensemble disagreement and actual error |
| validation progress | 6/14 → 13/14 (on-policy data round + three planner/perception fixes) |
| planning latency | 167 ms mean / 346 ms p95 per decision, single CPU process |
| surprise threshold | 12.3 mm (95th percentile of validation +8-step error) |

## 15 judge questions

1. **Is this really a world model, or a simulator in disguise?** The planner never queries the simulator. It sees a
   noisy camera image, and the only thing that tells it what an action will do is the learned network (0.29 M parameters
   per member) trained on recorded episodes. The simulator only plays the role of "the real world".
2. **How do predictions influence action choice?** Every candidate is scored *only* on the predicted outcome
   (progress, grasp/place/collision/drop probabilities, ensemble disagreement). Switch predictions off (random
   candidate from the same generator, same budget) and success drops from 9/10 to 0/10.
3. **Isn't the random baseline a straw man?** Yes, partly — so we also ran a hand-written scripted controller with
   the same perception: it scores 9/10 like VISOR. We report that openly. VISOR reaches that level without
   hand-coding retries, recovery or ordering.
4. **How was the data collected?** 300 scripted-expert episodes in randomized scenes with 18 % deliberately injected
   failures (offset grasps, early closes, drops) and 15 % random exploration, plus 120 episodes of the planner's own
   behaviour (DAgger-style) so the model sees its own mistakes. On hardware, the expert is replaced by leader-arm teleoperation.
5. **How do you avoid test-set leakage?** Episodes are split as whole episodes / scene configurations; architecture
   choice and every planner fix used validation seeds (850000+) only; the checkpoint hash was frozen before the test
   seeds (900000+) were ever run.
6. **Why object-centric?** Cube tokens are colour-agnostic and share weights, so the model learns "a cube" once. It beat
   the flat MLP in prediction (7.8 vs 10.4 mm at +16) and, more importantly, in closed loop (9/10 vs 6/10).
7. **What does the ensemble buy you?** Disagreement correlates with real error (ρ = 0.84) and is penalised in the
   score, steering the planner away from futures the model is unsure about.
8. **What is the surprise monitor?** After each executed half-chunk, VISOR compares the observed cube positions with what
   it predicted 8 steps earlier. Above the validation 95th percentile (12.3 mm) it re-observes, halves speed and replans —
   shown in the cube-push video.
9. **How does base relocation work without re-measuring?** The arm moves its wrist marker through 6 poses; matching
   commanded positions (robot frame) to observed ones (camera frame) with a 2-D Kabsch fit gives the base pose. Without
   it, all 5 relocated test scenes fail; with it, all 5 succeed.
10. **Where does it fail?** 5/25 test failures, mostly hover/re-grasp loops near bin walls or crowded cubes, and
    perception errors: cubes hidden under the arm remembered at stale positions, a jaw blocked by a bin wall read as
    holding a cube. From the true state the model is accurate (~8 mm); from the perceived state the error doubles.
11. **Does it predict failures, not just successes?** Yes: event heads are trained on injected failures. On the
    counterfactual test the model caught most real place events but missed most rare accidental grasps/drops of
    non-chosen actions — shown in the "incorrect prediction" figure.
12. **How fast is it?** 167 ms mean per decision on one CPU process (80 imagined futures × 5 ensemble members); the arm
    executes 0.4 s per decision, so planning keeps up in real time.
13. **Is it safe?** Every command passes a safety filter: joint and speed limits (2 rad/s), fingertip ≥ 5 mm above the
    table outside bins, workspace box, and an e-stop that holds the pose.
14. **What would change on real hardware?** Camera intrinsics/extrinsics, a fine-tune on ~1 h of real teleoperated data
    in the same state/action format, and the LeRobot leader arm for demonstrations. The perception, calibration,
    planner and safety layers carry over.
15. **What did you not do?** No real robot, no images as model input (we use an object-state world model fed by
    perception), uniformly coloured cubes only, top-down grasps within the arm's 14–26 cm feasible ring.
