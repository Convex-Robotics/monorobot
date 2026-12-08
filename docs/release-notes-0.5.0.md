# monorobot 0.5.0

monorobot 0.5.0 adds new robots, all previews: the SO-100 pair, the AgileX
arms, the UFACTORY arms, the Universal Robots arms, the Franka FR3 and Panda,
the OpenArm 2.0 and 1.0, the Reachy Mini (the first head), the Unitree G1 and
R1, two SO-101 arms as one robot, the LeKiwi, XLeRobot, the Interbotix
X-series arms, the ROBOTIS OMX pair and OpenMANIPULATOR-X, the Koch v1.1
pair, the Trossen WidowX AI, the Elephant Robotics desktop arms, NAO 6, the
Kinova Gen3 and the RB-Y1. Each
robot family is now one declaration file in `monorobot/robot_types/`. The
window's Lower now reaches more of the arms that hold after a Stop, and a
two-arm SO-101 set is made, run, calibrated, lowered and put down from the
window. It also checks each arm of
a robot with two arms and sets an app's environment up with only the drivers
that work on this computer. What changed since 0.4.0
is below; everything else is as in [release-notes-0.4.0.md](release-notes-0.4.0.md).

Apps built with 0.5.0 need an engine of 0.5.0 or newer, so an older Robot App
Store refuses them before a download. Python 3.12 or newer.

## New robots (previews)

Preview: not yet run on a real robot. Every new driver has been tested only
against stand-ins.

- **Hugging Face SO-100, follower and leader** (`hf_so100_follower`,
  `hf_so100_leader`): the first version of the SO-101 arm, driven through the
  same LeRobot classes, with the SO-100's joint limits. Its board answers as an
  SO-101's. In the window, first forget the arm it found as an SO-101, then add
  it by hand as an SO-100; until then it is driven as an SO-101. It uses the
  `hf_so101` extra. The owner's checklist is `scripts/check_so100.py`.
- **AgileX Piper, Piper H, Piper L, Piper X and NERO** (`agilex_piper`,
  `agilex_piper_h`, `agilex_piper_l`, `agilex_piper_x`, `agilex_nero`), over
  CAN through the arm's USB-CAN module (the `agilex_piper` extra). The engine
  speaks the arm's CAN messages itself and uses the arm's own planned moves.
  Bind one from a terminal: `monorobot robot bind <robot> --kwarg
  channel=can0`; the window cannot add a CAN robot yet. Connect moves
  nothing. A stop is the maker's electronic emergency stop: the arm lowers
  itself slowly onto whatever is under it, then takes no move until
  `reset_after_stop()` (the arm goes limp) or a power cycle. An app that
  finishes normally with every motor on first moves the arm slowly to its home
  pose, then sends that stop. A Stop, an app that fails while run from the
  window, an arm with only some motors on, or a move home that fails sends the
  stop where the arm is. On the NERO, the frames of its seventh joint (0x170
  out, 0x2A9 in) and the 0xFF byte that enables its motors are not confirmed
  in the maker's sources. The owner's
  checklist is `uv run --extra agilex_piper python scripts/check_piper.py`.
- **UFACTORY xArm 5, xArm 6, xArm 7, Lite 6 and 850** (`ufactory_xarm5`,
  `ufactory_xarm6`, `ufactory_xarm7`, `ufactory_lite6`, `ufactory_850`), over
  Ethernet through the maker's SDK (the `ufactory_xarm` extra). Add one by its
  address. Connect checks the arm is the model of its type and moves nothing;
  it leaves alone an arm that another program is moving or has paused, and
  it refuses an arm that reports an error or a warning (a collision, say),
  sending it nothing that enables or moves it. Fix the cause, then call
  `clear_errors()`, which clears them only when called, and connect again. A stop
  is `set_state(4)`: the arm stops where it is, motors on. The `gripper`
  setting picks the xArm Gripper, the G2 or the Lite 6 gripper. A stop during
  a gripper move always stops the gripper too, however late the arm answers
  `set_state(4)`: the Lite 6 gripper by its own stop, the xArm Gripper and
  the G2 by a hold where they are. A close whose fingers squeeze something
  keeps its closing goal, so the squeeze stays. A gripper move that can no
  longer read its fingers holds them where a fresh read finds them. The owner's
  checklist is `uv run --extra ufactory_xarm python scripts/check_xarm.py`;
  when the arm reports an error or a warning, it asks before it clears them.
- **Universal Robots** e-Series (UR3e, UR5e, UR10e, UR16e, UR20, UR30) and
  CB3 (UR3, UR5, UR10), one type per model (`universal_robots_ur5e` and so
  on), over Ethernet with no extra. PolyScope X is not supported. The owner's
  checklist is `uv run python scripts/check_ur.py`.
- **Franka FR3** (`franka_fr3`), over Ethernet to its Control unit through
  franky-control (the `franka` extra), on Linux x86_64 only. Add it in the
  window by its Control unit's address, or bind it from a terminal.
  Release the brakes and activate FCI in the maker's Desk first; the driver
  does neither. Connect moves nothing. A stop ends the running motion, and the
  arm holds its pose. It needs robot system 5.9.0 or later; on an older one,
  connect says to update the arm in the maker's web interface. The FR3, FR3v2
  and FR3v2.1 are all `franka_fr3`. The owner's checklist is
  `uv run --extra franka python scripts/check_franka.py`.
- **Franka Panda** (`franka_panda`, the maker's FER), over Ethernet to its
  Control unit through panda-python 1.1.1, which bundles the Panda's own
  libfranka 0.9.2 (the `franka` extra, as the FR3), for robot system 4.2.1 or later,
  on Linux x86_64 only, added as the FR3 is. On another robot system, connect says
  to update the arm, or to use the FR3 type for an FR3. Its moves are a torque
  loop on this computer, so a real-time kernel matters more than for the FR3,
  and the arm is compliant: it may land a little off its target, and the
  driver decides each move's success from the arm's state after it. No move
  starts unless the arm is Idle with no error, since panda-python would
  otherwise clear an error by itself; `recover_from_errors()` clears one, only
  when called. A stop ends the running move and the arm stays where it stops.
  The limits are the maker's FER table, 0.05 rad inside each end. The Panda
  shares the FR3's extra (franky-control and panda-python imported together in
  one process on Linux x86_64), so one app may list an FR3 and a Panda. The
  owner's checklist is
  `uv run --extra franka python scripts/check_franka.py --model panda`.
- **Pollen Robotics Reachy Mini**, Lite and Wireless (`pollen_reachy_mini`),
  the first robot of the new kind `head`: a head that tilts and turns on a
  body that turns, with two antennas. Apps use `move_head`, `look_at`,
  `set_antennas`, `turn_body`, `get_head_pose`, `wake_up` and `sleep`, in
  radians, metres and seconds, the head's angles counted from the body. The
  driver speaks the maker's daemon's HTTP API on port 8000 with no extra: add
  it by address, `localhost` for a Lite (its daemon runs on this computer) or
  `reachy-mini.local` for a Wireless. Connect takes daemon 1.14.0 or a newer
  1.x, never starts or wakes the robot, and moves nothing. Every move is the
  daemon's own timed move. With the motors off, every move but `wake_up()`
  and `sleep()` is refused (`RuntimeError`) until `wake_up()`; `sleep()` ends with the
  motors off. `wake_up()` and `sleep()` also turn the body to face front. A
  move that would take the head through straight behind the base is refused,
  since the daemon would turn it the long way round. A stop cancels this
  driver's move and the moves other programs started through the daemon's
  HTTP API (a move another program runs through the maker's Python SDK is
  not reached: cut the power for that), and the robot stays where it stopped
  with its motors on. The driver never asks the daemon for the camera, the
  microphones or the IMU.
  The owner's checklist is `uv run python scripts/check_reachy_mini.py
  --host localhost`.
- **Unitree Go2-W** (`unitree_go2w`): the Go2 with a wheel on each foot,
  through the same sport service and the same `unitree_go2` extra as the Go2
  EDU (below), with its own URDF's joint limits. Gaits `walk` and `trot`, no
  tricks or toggles (which ones the Go2-W refuses is not confirmed). The
  twelve leg joints are read as the Go2's; the wheel speeds, if the robot
  sends them, come in the telemetry's `extra` as `wheel_fr`, `wheel_fl`,
  `wheel_rr` and `wheel_rl`. Its stop is the Go2 EDU's.
- **Unitree G1 EDU, 29 and 23 joints, and R1 EDU** (`unitree_g1_29dof`,
  `unitree_g1_23dof`, `unitree_r1`), the first robots of the new walking
  humanoid class, over Ethernet through the maker's walking and arm action
  services, with the same copy of the maker's SDK as the Go2 (the
  `unitree_humanoid` extra: cyclonedds 11.0.1, macOS and Linux x86_64,
  Python 3.12 or 3.13). Add one in the window by the robot's address, or
  bind one from a terminal: `monorobot robot bind <robot> --kwarg
  host=<the robot's address>`. Apps walk them by velocity
  (`move_base`, each call walks for at most 1 s), walk them straight to a
  point (`navigate_to`), stop them walking (`stop_base`) and play the maker's
  gestures (`gesture`: on the G1 `wave` and the arm actions such as
  `hands_up`, `clap` and `shake_hand`; on the R1 `wave` only). Each arm's
  joints are read only, with the limits of the maker's URDF; nothing moves a
  joint by angle. Connect moves nothing, reads the robot's build
  (`mode_machine`) and its state machine, and refuses a G1 of the other
  build. Walking and gestures are sent only in the maker's walking states the
  driver knows. A stop stops walking and leaves the robot standing; the
  driver never damps it, since a damped humanoid falls. Hold the maker's
  remote during every run. After a stop during an arm gesture the arms keep
  it until lowered with the remote, or with the owner's checklist's
  `--release`; the robot lowers them by itself within 20 seconds, so the
  arms may move with no app running. On the G1, taught motions (the arm
  motions the owner taught that robot with the maker's own tools) are listed
  by the robot as it connects and play as `gesture("taught/<name>")`;
  `gestures()` lists every name a robot takes. The engine never records a
  motion, and one that swings the arms wide can unbalance the robot. A Stop
  during a taught motion stops it first, then stops walking; the arms may
  move back to their resting pose. The owner's checklist is `uv run --extra
  unitree_humanoid python scripts/check_unitree_humanoid.py --slug
  unitree_g1_29dof --host <the robot's address>`; it asks before the one 1 s
  walk and before each gesture, times each gesture, checks on the arm action
  state that `hands_up` moved the arms (and if not, puts both forms of the
  maker's request in its report), lists the taught motions and, after a
  yes, plays one.
- **Enactic OpenArm 2.0**: one arm (`enactic_openarm`), two arms
  (`enactic_openarm_bimanual`) and each as a leader
  (`enactic_openarm_leader`, `enactic_openarm_bimanual_leader`), over CAN-FD
  (1 Mbit/s arbitration, 5 Mbit/s data), one arm per bus, through the owner's
  USB-CAN adapter (the `enactic_openarm` extra, the Piper's python-can pin).
  The engine speaks the Damiao motors' CAN messages itself. Linux only, from a
  terminal: `monorobot robot bind <robot> --kwarg channel=can0` (two arms:
  `right_channel` and `left_channel`); the `side` and `offsets` settings
  give an arm's side and its calibration. Connect turns nothing on and
  refuses a motor in a fault or a joint that reads outside its range (the
  arm's zero does not match). The first move turns the motors on, held where
  the arm is; moves are linear in joint space at a quarter of the maker's
  joint speeds at most, with no gravity term, so a loaded joint sits a few
  degrees below its target. A Stop holds the arm where it is, its motors on,
  while the computer and the driver keep running; if either stops, or the CAN
  adapter is unplugged, the arm falls after the motors' timeout. Keep the arm
  over a clear area. At the end of an app with no Stop the arm moves by itself
  to hang straight down, then its motors turn off; after a Stop it holds until
  `monorobot robot lower` or `monorobot robot release`. The leaders are read
  only: their motors never turn on. The owner's checklist is
  `uv run --extra enactic_openarm python scripts/check_openarm.py --slug
  enactic_openarm --channel can0`.
- **Enactic OpenArm 1.0**: one arm (`enactic_openarm_v1`) and two arms
  (`enactic_openarm_v1_bimanual`), over CAN-FD, one arm per bus, from a
  terminal on Linux only, as the OpenArm 2.0 (the `enactic_openarm` extra).
  It has the OpenArm 2.0's calls, stop, hold and end of an app, with the 1.0's
  own frames and flange (`openarm_<side>_hand`) for `move_to_pose`, and its
  linkage gripper (each finger 0 to 0.044 m; `gripper_get_width()` is the
  share of that opening). The left gripper's direction is not confirmed on a
  real arm: the owner's checklist reads it first. The hold uses the 2.0 gains,
  not yet measured on a 1.0 arm. A 1.0 leader is read with the OpenArm leader
  types, and goes with a 1.0 follower; whether 1.0 and 2.0 arms mix (joints 6
  and 7 turn about other axes) is not confirmed. The owner's checklist is
  `uv run --extra enactic_openarm python scripts/check_openarm.py --version
  1.0 --slug enactic_openarm_v1 --channel can0`.
- **Elephant Robotics myCobot 280, myCobot 320 and mechArm 270**, the M5
  versions (`elephant_mycobot_280`, `elephant_mycobot_320`,
  `elephant_mecharm_270`), over their USB-C cable at 115200 baud with no
  extra: the engine speaks the arm's serial commands itself, from pymycobot
  4.0.7's command codes (MIT). The base board must run the maker's
  Transponder firmware. Add one by hand and pick its port: its USB chip is a
  common one, so it is not found by itself. On Linux, add yourself to the
  `dialout` group and log in again. Connect opens the port as the maker's
  library does, reads the firmware versions and the angles, refuses a missing,
  `-1` or short reply (never zeros), and moves nothing; whether opening the
  port restarts the arm's board is not confirmed, so hold the arm the first
  time. `move_joints` sends one command with the arm's speed number by our own
  map (100 is 160 deg/s on the 280, 120 on the 320 and the 270), half of it at
  most; `move_to_pose` follows a straight line solved on the maker's URDF, the
  tip at 0.1 m/s at most. A Stop sends the arm's stop command and the servos
  hold where they are, with no program running. At the end of an app the arm
  stays where it is. The arms have no brakes: support the arm before switching
  it off. No gripper calls; the Pi and Jetson versions are not supported. The
  owner's checklist is `uv run python scripts/check_mycobot.py --slug
  elephant_mycobot_280 --port <the arm's port>`.
- **Interbotix WidowX 250 S, ViperX 300 S, and the WidowX 250 S as a leader**
  (Trossen Robotics; `interbotix_wx250s`, `interbotix_vx300s`,
  `interbotix_wx250s_leader`), on Dynamixel servos through the owner's U2D2
  board over USB (the `interbotix_xsarm` extra). Add one by hand and pick its
  port: the board's chip is a common one, so it is not found by itself. On
  Linux, add yourself to the `dialout` group and log in again. Apps use
  `move_joints`, `move_to_pose` (straight-line waypoints solved on the
  maker's URDF), the gripper (`gripper_open(width)` takes the opening between
  the fingers in metres), and read each servo's setup, temperature, voltage
  and error, and the step rate. The servos hold with their torque on while
  powered, with no program running. The first connect with torque off (the
  arm resting on its sleep pose, just after power-up) writes the maker's
  setup values that differ, a primary servo before its shadow; with torque on
  it writes nothing and refuses any difference. A Stop holds the arm where it
  is. On an arm taken over holding, before its first move, a Stop keeps each
  goal it was found with when that goal is within 30 ticks (2.6 degrees) of
  where the joint reads, so a loaded joint does not settle lower at each
  Stop; otherwise, and after a move, each goal is written where its joint
  reads. A Stop that comes while the arm lowers or folds has its hold written
  even when that move closes the bus first. A servo that reports an error, or
  a read that gets no answer, during a move stops the driver, and each joint
  that answers is then held where it reads, so a blocked joint stops pushing;
  one that does not answer keeps its last goal. The first move on an arm
  found with its torque off writes each joint's goal where it reads and reads
  every goal back before torque turns on: a goal a servo did not take leaves
  torque off, with nothing moved. A joint lying just past its servo's position
  limit (at most 0.1 rad, our number) is first moved back to that limit as
  torque turns on; one further past is refused with torque left off and
  nothing moved: support the arm and move that joint back by hand. A servo
  that overloads or overheats turns its own torque off and the arm drops, and
  a gripper squeezing hard can let go: keep loads light and the arm over a
  clear area. At the end of an app with no Stop the arm moves by
  itself, slowly, to its sleep pose, then torque turns off (an arm whose
  torque never came on is left as it is). It takes the checked way down of
  Lower and release (see "Lower from the window"), so it may rise first. If
  that way is blocked, or the arm doesn't reach its sleep pose in time, it
  holds where it is with torque on instead of pushing. An arm left holding is
  lowered from the window with Lower and release. Connect refuses a servo
  whose bus watchdog was set by other software or has tripped, and an arm
  with a servo one ID past its model's last (a bigger arm); the engine never
  writes a servo's bus watchdog, and its Dynamixel bus refuses such a write.
  The leader is read only: it refuses an arm with torque on and never turns
  torque on. The owner's checklist is `uv run --extra interbotix_xsarm python
  scripts/check_dynamixel_arm.py --slug interbotix_wx250s --port <the arm's
  port>`; its last step asks before it runs Lower and release, and Ctrl+C
  during that step or its end-of-app step stops the arm where it is,
  holding.
- **Interbotix PincherX 100 and 150, ReactorX 150 and 200, WidowX 200 and
  250, ViperX 250 and 300, and the ViperX 300 S as a leader** (Trossen
  Robotics; `interbotix_px100`, `interbotix_px150`, `interbotix_rx150`,
  `interbotix_rx200`, `interbotix_wx200`, `interbotix_wx250`,
  `interbotix_vx250`, `interbotix_vx300`, `interbotix_vx300s_leader`), added
  by hand as the WidowX 250 S is (the `interbotix_xsarm` extra). They have
  the WidowX 250 S's calls, setup rules, Stop, fault hold, first torque on,
  app end and Lower and release,
  with four joints on the PincherX 100 and five on the others (no forearm
  roll; the PincherX 100 has no wrist rotate either), each model's servos,
  directions and limits from its maker's config and URDF. No maker file gives
  these arms a raised pose to go through, so when the direct way down to the
  sleep pose is blocked nothing moves and the arm stays as it was (one that
  held still holds). The ReactorX 200's shoulder is slower (1 rad/s in its
  URDF), so its slowest way down takes about 38 s, against about 12 s on the
  others. Connect refuses an arm with a servo one ID past its model's last (a
  bigger arm), and says when a servo of its model does not answer that this
  may be a smaller arm. The ViperX 300 S leader is read only, as the WidowX
  250 S leader. The owner's checklist is the WidowX 250 S's, with the arm's
  own slug: `--slug interbotix_px100`.
- **ROBOTIS OMX-F and OMX-L** (`robotis_omx_f`, `robotis_omx_l`), on
  Dynamixel servos, each through its own USB-C board (the `robotis_omx`
  extra), added by hand as the Interbotix arms are. They have the Interbotix
  arms' calls, with five joints; the gripper opens fully only. Every joint is
  kept inside one turn (the maker turns joint 1 further). The stop, the setup
  rules, the drop on a servo fault and the hold after one, the first torque
  on and the app end are the Interbotix arms';
  the app end goes to the maker's home pose with joint 3 moved 0.02 rad inside
  its limit, by the way down Lower and release takes: through the maker's
  init pose (every joint 0) first when the direct way is blocked, so it may
  rise first, and it holds where it is with torque on instead when that way
  is blocked too or it doesn't get there in time. Lower and release, from the
  window, is the Interbotix arms' too, to that home pose: the maker doesn't
  say this pose is safe with its motors off, so it may settle (see "Lower
  from the window"). The OMX-F's port is never opened at 1200 bit/s, a rate
  that can reset its board, and connect refuses an arm with a servo one ID
  past its last (a bigger arm). The OMX-L is read only, its handle too. The
  owner's checklist is `uv run --extra robotis_omx python
  scripts/check_dynamixel_arm.py --slug robotis_omx_f --port <the arm's
  port>`.
- **ROBOTIS OpenMANIPULATOR-X** (`robotis_open_manipulator_x`), an older
  ROBOTIS arm, still documented: four joints and a gripper on Dynamixel
  servos, through the owner's U2D2 board over USB, added by hand (the
  `robotis_omx` extra). It has the OMX-F's calls with four joints, the limits
  of the maker's URDF (the maker sets no servo limits) and the gripper at the
  maker's Goal Current; the gripper opens fully only. The setup rules and the
  Stop are the Interbotix arms'; connect refuses a gripper servo that is not
  reversed, as the maker sets it. The maker names no resting pose, so at the
  end of an app it holds where it is with torque on (an arm whose torque
  never came on is left as it is), and it has no Lower: support it, then
  switch it off. `move_to_home` goes to the maker's init pose, every
  joint 0. The owner's checklist is `uv run --extra robotis_omx
  python scripts/check_dynamixel_arm.py --slug robotis_open_manipulator_x
  --port <the arm's port>`; it holds where it is at the end-of-app step and
  has no Lower step.
- **Koch v1.1, follower and leader** (the project's own name for its arms;
  `koch_v11_follower`, `koch_v11_leader`), on Dynamixel servos, each arm on
  its own board over USB, added by hand (the `robotis_omx` extra, which does
  not install LeRobot). The maker publishes no URDF and no joint limits, so
  apps get `move_joints`, `move_to_home` (the middle pose the arm was
  calibrated at) and the gripper (opens fully only), with no `move_to_pose`
  and no tip pose. Calibrate each arm once with LeRobot's own tools,
  `lerobot-calibrate --robot.type=koch_follower --robot.port=<port>
  --robot.id=koch_v11_follower` (the leader: `--teleop.type=koch_leader`,
  `--teleop.port=<port>`, `--teleop.id=koch_v11_leader`), or give the driver
  another id as `robot_id`; without that file, connect refuses. The
  follower's limits are our own, cut at connect to that calibration's ranges,
  0.02 rad inside each end, and written into the servos' own limits, each
  joint in position mode within one turn. Connect refuses a servo that does
  not carry the file's calibration and a joint that reads outside its range;
  nothing moves then. Which end of the gripper's range is open is not
  confirmed on a real arm. A Stop holds the arm where it is; the maker names
  no resting pose, so at the end of an app it holds too (an arm whose torque
  never came on is left as it is), and it has no Lower: support it, then
  switch it off. Power it as the maker's build guide says:
  the engine does not check its wiring. The leader is read only: it refuses
  an arm with torque on and never turns torque on. The owner's checklist is
  `uv run --extra robotis_omx python scripts/check_dynamixel_arm.py --slug
  koch_v11_follower --port <the arm's port> --robot-id koch_v11_follower`.
- **Trossen WidowX AI, follower and leader** (`trossen_wxai`,
  `trossen_wxai_leader`), over Ethernet to the maker's Arm Controller through
  the maker's trossen-arm 1.11.0 (the `trossen_arm` extra; wheels for macOS on
  Apple silicon and Linux only). Add one in the window by the controller's
  address (192.168.1.2 from the factory; give this computer a manual address
  on 192.168.1.x), or bind it from a terminal with `--kwarg host=<the
  address>`. The controller's firmware must be 1.11.x: on another, connect
  says to update it with the maker's firmware tool. Connect moves nothing and
  refuses a controller in an error state; the driver never clears an error
  and never reboots the controller. The controller runs every motor loop:
  `move_joints` is one position goal it interpolates, at half its joint speed
  caps at most, and `move_to_pose` streams a straight tip path solved on the
  maker's URDF at 50 Hz, every point checked before anything is sent, at up to
  0.25 m/s. The gripper's force is capped by the `gripper_force_n` setting
  (20 N by default, 40 N at most). A Stop during a gripper move always holds
  the gripper where it is, unless its fingers squeeze something, which keep
  their closing goal; a Stop before the gripper's goal is sent leaves the
  gripper alone. After a Stop, a hold is the last thing the controller is
  sent, even when the Stop lands while a goal is on its way or while the
  connection closes (once the close has begun its clean-up, the Stop sends
  nothing: the controller then holds as it does when any connection ends). A
  Stop holds the arm where it is with its motors, and so does the controller
  when the connection is lost, while it has power; it is not a brake, so a heavy load can make the arm sag, and if
  the arm's power is cut it may drop. At the end of an app with no Stop, a
  follower the driver moved goes slowly to its sleep pose, then the driver
  closes its connection; after a Stop the arm holds where it stopped. The
  leader holds, takes joint moves while it holds, or goes weightless for a
  person to move it with one command to the controller; whether one command
  keeps it weightless is not yet confirmed on a real arm. No force feedback.
  Lower, from the window, moves the follower or the leader slowly to its
  sleep pose, where its controller keeps holding it while it has power: it
  is folded but still powered (see "Lower from the window"). The owner's
  checklist is `uv run --extra trossen_arm python scripts/check_widowx_ai.py
  --host 192.168.1.2` (add `--leader` for a leader); its last step asks
  before it runs that Lower, and Ctrl+C during that step or its app-end step
  stops the arm where it is.
- **Two SO-101 arms as one robot**: two followers (`hf_so101_bimanual`) or
  two leaders (`hf_so101_bimanual_leader`), each arm on its own board and
  port, through the single SO-101's driver (the `hf_so101` extra). Ten
  joints, the left arm's five then the right's; `get_left_arm()` and
  `get_right_arm()` drive one arm, and `move_to_pose` is per arm, in the
  driver's own process only (with `isolate: true` an app gets each arm's
  side and joint positions, as with OpenArm). Each arm keeps its own
  calibration, made as one SO-101's. Make the set in the window from two
  SO-101 arms already in My robots (see "Two-arm sets in the window"), or
  bind it from a terminal: `monorobot robot bind hf_so101_bimanual --kwarg
  left_port=... --kwarg right_port=...`, with `left_robot_id` and
  `right_robot_id` for each arm's calibration id. One stop freezes both arms
  with torque on; at the end of an app with no stop each arm folds to rest
  and turns torque off only once it is there. A stop of the leaders turns
  torque off on both. Teleop mirrors both grippers. The owner's checklist is
  `uv run --extra hf_so101 python scripts/check_so101_pairs.py --slug
  hf_so101_bimanual --left-port ... --right-port ...`.
- **LeKiwi, wired by USB** (`lerobot_lekiwi`): an SO-101 follower arm and a
  three-wheel omni base on one bus, added by hand with its USB port (the
  `hf_so101` extra). It shows as a base, so apps that ask for an arm are not
  offered it. Base speeds are capped at 0.2 m/s and 1 rad/s, our numbers;
  the wheels stop by themselves half a second after an app stops calling
  `move_base`, while the driver runs. A Stop stops the wheels and holds the
  arm where it is. If the driver stops or the cable comes out, the arm keeps
  holding but the wheels keep their last speed until the robot's power is
  cut. At the end of an app the wheels stay stopped with their torque on.
  Connect never turns torque off on a holding arm. Calibrate it first from a
  terminal with `lerobot-calibrate --robot.type=lekiwi --robot.port=...
  --robot.id=... --robot.cameras='{}'` (the cameras off, or LeRobot opens
  the computer's own); that command turns torque off on every motor first,
  so support the arm before you run it. A run from the window sends it only
  what its driver takes: its port, its calibration id and `on_exit`, with
  none of the SO-101's calibration seed, connect mode or rest pose. Not
  through its Raspberry Pi. A LeKiwi's board is no longer offered as an
  SO-101 arm. The owner's checklist is `uv run --extra hf_so101 python
  scripts/check_so101_pairs.py --slug lerobot_lekiwi --port ...`.
- **XLeRobot with its omni base, wired by two USB cables** (`xlerobot_omni`):
  two SO-101 follower arms, a head of two servos and three omni wheels on two
  boards, each board on its own USB cable (the `hf_so101` extra). The left
  board holds the left arm and the head, the right board the right arm and
  the wheels. From a terminal only: `monorobot robot bind xlerobot_omni
  --kwarg left_port=... --kwarg right_port=...`; it doesn't show in the app.
  It needs XLeRobot's own calibration, made with the project's tools from a
  terminal; without it, it doesn't connect. Apps get base calls (`move_base`
  capped at 0.1 m/s and 0.5 rad/s, half LeKiwi's, our numbers) and the
  SO-101's calls on ten joints, the left arm's then the right's;
  `get_left_arm()` and `get_right_arm()` drive one arm, and `move_to_pose`
  is per arm, in the driver's own process only (with `isolate: true`, the
  default, an app gets each arm's side and joint positions, so it has no
  call for one arm alone). The head is held still and never moved; its two
  servos are read in the telemetry. A Stop stops the wheels and holds both
  arms. If the driver stops or a cable comes out, the arms keep holding but
  the wheels keep their last speed until the robot's power is cut, so keep
  the wheels off the ground until it has been run on a real robot. At the
  end of an app with no stop the wheels stay stopped with their torque on,
  and each arm folds to rest and turns its torque off only once it is there.
  Its arms hold only while the power station has charge. Not through a
  Raspberry Pi; the two-wheel and mecanum bases are not driven by this
  driver. The owner's checklist is `uv run --extra hf_so101 python
  scripts/check_xlerobot.py --left-port ... --right-port ...`.
- **Aldebaran NAO 6** (`aldebaran_nao6`), on NAOqi 2.8, over the network
  through LibQi (the `aldebaran_nao` extra: `qi` 3.1.5, the Pepper's, on
  macOS 13 or later with Apple silicon or Linux x86_64, Python 3.12), a
  walking humanoid. Add it in the window by its address and port (9559).
  Apps walk it by velocity (`move_base`, each call one bounded walk step of
  at most 1 s), walk it straight to a point (`navigate_to`), stop it walking
  (`stop_base`), play the maker's standing gesture `hello` (`gesture`; more
  join once their names are read on the maker's NAO tag list and played on a
  NAO) and read each arm's joints;
  nothing moves a joint by angle. Connect NAO sitting or crouched: connect
  refuses a standing NAO and a Pepper, turns Autonomous Life off, keeps the
  arms out of the walk, wakes NAO up and stands it up. Walking and gestures
  are sent only while NAO stands, its fall manager is on and its legs are
  stiff and not too hot; the driver never changes the fall manager. A Stop
  is the maker's `stopMove()` alone: NAO stops walking and stays standing,
  balanced by its own controller, and never goes limp; a gesture already
  playing finishes, and no walk or gesture is sent until it has ended. At
  the end of an app NAO crouches with the maker's rest move, then relaxes,
  after a Stop too. Keep a person within reach during
  every run. The walking speeds are our numbers. Not confirmed: that LibQi
  for Python 3 talks to NAOqi 2.8, and whether the standing gestures move
  the legs. The owner's checklist is `uv run --extra aldebaran_nao python
  scripts/check_nao.py --ip <NAO's address>`.
- **Kinova Gen3, 7 joints and 6 joints** (`kinova_gen3_7dof`,
  `kinova_gen3_6dof`), over Ethernet to the arm's own controller, on macOS
  and Linux, added in the window by its address (the `kinova_gen3` extra).
  The maker's Python API is not on the package index, so the engine keeps a
  copy of its BSD-3 Kortex API 2.8.0, with its message modules generated
  again from the maker's .proto files for protobuf 6.33.5; the extra pins
  protobuf, so an app whose own packages need another protobuf may not
  install with a Kinova arm. The login is the maker's factory one unless the
  `username` and `password` settings are given, and the robot's settings
  keep them in plain text. Connect moves nothing and refuses a Gen3 lite,
  another number of joints, firmware below 2.8, any servoing mode but
  single-level, and an arm in fault; it never clears a fault or changes the
  mode. Every move is one joint goal with a duration that the arm's own
  controller runs, at most half the maker's top joint speed;
  `move_to_pose` is solved on the maker's description and sent as a joint
  goal, its tip speed capped at 0.25 m/s, so the tip does not move in a
  straight line. The joints that turn without end are held to one turn, and
  a move that takes one across 0 is timed as if it went almost a full turn,
  since which way round the arm takes it is not confirmed. A Stop is the
  arm's own Stop: it holds where it is with its motors while it has power.
  Whether that Stop also ends a gripper command is not confirmed, so a Stop
  that comes while a gripper command of this driver's is running also sends
  the gripper a speed of 0, however soon that command returns; that this
  holds the fingers is not confirmed on a real arm. A Stop goes out at once,
  right behind a move or a gripper command the arm has yet to answer: it is
  not kept waiting for that answer. A move the arm does not answer within 3 s
  is sent the arm's Stop, and a gripper command it does not answer is sent
  the gripper's speed of 0. A move that ends on the arm's abort notice, or
  away from its goal, is sent the arm's Stop too, since the arm's notices
  can't be tied to the move they are for; after a Stop that ended a move,
  the next move first waits up to 1 s for the stopped move's own notice.
  Commands sent from several threads at once (an app's moves, telemetry, a
  Stop) reach the arm whole. The words of a Lower that did not get there say the arm holds only
  when the arm took the Stop the driver sent it: one it refused gives "The
  arm did not take its Stop, so it may still be moving. Use the arm's own
  emergency stop." At the end of an app nothing moves. Whether the arm has mechanical brakes is not yet read from a
  real arm: if its power is cut or its own E-stop is pressed it may sag or
  fall. Lower, from the window, is one slow move to the maker's Retract pose,
  where the arm's controller keeps holding it while it has power: it is
  folded but still powered (see "Lower from the window"). The owner's
  checklist is `uv run --extra kinova_gen3 python scripts/check_kinova.py
  --slug kinova_gen3_7dof --host <the arm's address>`; its last step asks
  before it runs that Lower, and Ctrl+C during that Lower, its turns or its
  gripper moves stops the arm where it is.
- **Rainbow Robotics RB-Y1 A and RB-Y1 M** (`rainbow_rby1_a`,
  `rainbow_rby1_m`), wheeled humanoids, over the network through the maker's
  rby1-sdk 0.10.1 (the `rainbow_rby1` extra: macOS 14 or later on Apple
  silicon, or Linux x86_64 and arm64 with Ubuntu 22.04 or later, Python 3.12
  or 3.13). Add one by its address. The RB-Y1 weighs about 131 kg. Apps move
  its arms, head and base; never its torso. Each arm move is one joint
  command with no torso part, at most half the URDF's joint speeds; a
  `move_to_pose` is solved on the maker's URDF and sent the same way, with
  the tip at most 0.25 m/s (its path is not a straight line). The base is
  capped at 0.3 m/s and 0.5 rad/s and stops by itself 1 s after the app
  stops sending; the A has no sideways motion. No grippers. Connect changes
  nothing on the robot: it refuses one that is not ready, and only the
  owner's checklist readies it, asking first. A Stop sends the maker's
  whole-body stop, then cancels the control running; the servos stay on.
  What the robot does after a stop, and whether an arm command with no torso
  part leaves the torso still, are not confirmed on a real robot. Keep its
  hardware E-stop within reach during every run. The owner's checklist is
  `uv run --extra rainbow_rby1 python scripts/check_rby1.py --model a
  --host <the robot's address>`.

## Unitree Go2 EDU, repaired

The Go2 EDU (`unitree_go2`) installs from wheels now, and is marked Preview:
not yet run on a real robot, since its transport is new.

- The engine keeps its own copy of the maker's Python SDK (BSD-3-Clause, in
  `monorobot/hal/adapters/unitree_sdk/`, with its licence and the list of
  what was copied and patched). The `unitree_go2` extra installs only
  cyclonedds 11.0.1 (and the OpenCV the camera call uses), which has wheels
  for macOS and Linux x86_64 on Python 3.12 and 3.13. There is none for Linux
  arm64 (the robot's own computer) or Python 3.14, so there the type reads
  "no" and an app is set up without its driver. The copy has been run on
  cyclonedds 11.0.1 on a Mac against a stand-in on loopback; only a real robot
  can show it talks to the robot's own DDS.
- Settings: `host` (the robot's address, 192.168.123.161 over Ethernet) or
  `interface` (this computer's interface wired to it). Add one in the window
  by the robot's address, or bind one from a terminal: `monorobot robot bind
  <robot> --kwarg host=192.168.123.161`. A run from the window always uses the
  address the robot was added by: an `interface` in the app's robot.yaml is
  left out, so it can't reach another robot.
  Connect fails when the robot sends nothing within 10 s; on a Mac, allow the
  app that runs it under System Settings, Privacy and Security, Local Network.
- No low-level leg mode: `send_low_cmd`, `activate_low_level` and
  `deactivate_low_level` are gone. The flips, jumps, pounce, handstand,
  walking upright, free bound, free jump and cross step are gone; `hello`,
  `stretch`, `heart`, `dance1`, `dance2`, `sit`, `scrape` and the toggles
  `pose`, `classic_walk` and `free_avoid` stay.
- A stop sends `StopMove`: the dog stops walking and stays standing (stop
  effect `stops`, was `settles`). It damps (the dog lies down) only if
  `StopMove` fails or does not answer, or the dog still moves faster than
  0.05 m/s 0.5 s later. The Stop of the window, and an app that dies, also
  latch the driver. Closing the driver still damps.
- `move_base` must be sent again about every 0.1 s: 0.5 s after the last one
  that moves, the driver sends `StopMove` itself, while its process runs.
- The joint limits are the maker's URDF's; the thigh limits before had the
  wrong sign.
- The owner's checklist is `uv run --extra unitree_go2 python
  scripts/check_unitree_go2.py --slug unitree_go2 --host 192.168.123.161`
  (or `--slug unitree_go2w`). It times how long the dog keeps walking after
  one `Move` with no other.

## Robots added by their address alone

- The FR3, the Panda, the Go2 EDU, the Go2-W, the G1 EDU, the R1 EDU, the
  Kinova Gen3 arms, the WidowX AI pair and the RB-Y1 A and M are added in the
  window by their address and run apps from it, on the
  computers their drivers work on. Their drivers take the host alone and
  have no TCP port to try, so nothing is tried when one is added or before a
  run (the engine's log says the driver checks it when it connects); a robot
  that does not answer fails as its driver connects. Adding one takes no
  port: `POST /v0/robots` with a `net_port` for such a type is refused.
- A robot type's `address_kwargs` may name the host argument alone (the
  table's export carries it as a list of one), for a driver that checks the
  robot itself as it connects; such a type takes no `default_net_port`. In
  `GET /v0/robot-types`, the FR3's and the Panda's `add_by_hand` now hold
  `address`.

## Two-arm sets in the window

A two-arm SO-101 set (`hf_so101_bimanual`, the followers, and
`hf_so101_bimanual_leader`) is one robot with two boards, one per arm.
Preview: not yet run on a real robot.

- The window makes a set from two SO-101 arms already in My robots: `POST
  /v0/robots` with `ports`, one per arm, and `absorb`, the single arms on
  those boards. Each board is probed, read only, and every check runs before
  anything is saved; a set is never added by one port, and never without its
  probes. The two arms leave My robots and each keeps its calibration id; the
  set starts with no cameras and no rest pose of its own. An arm that holds
  must be lowered first.
- The set's id is made once, from the board that is its left arm when the
  set is made (`usb-set-<serial>`, or `usb-set-loc-<place>` for a board with
  no serial number), and never changes, not when the sides are swapped
  either. Its `devices` lists each arm's port, board, live state and
  calibration. The set is connected when both boards are, and its
  calibration is its worst arm's.
- A run sends the set's driver each arm's port and calibration id; a set
  with an arm out is refused as offline.
- Each arm is calibrated on its own, as the single SO-101 it is: `POST
  /v0/robots/{id}/calibrate` takes `device`, the arm.
- `PATCH /v0/robots/{id}` with `swap_sides` swaps the two arms, for when an
  app's "left" was the other arm.
- "I've put it down" asks both arms, read only. It is refused as offline
  while either arm's board is out, and while all six motors of either arm
  answer as an SO-101's: "{robot}'s right arm still has power. Switch it
  off first, then press I've put it down." An arm whose motors answer only
  in part, or not as an SO-101's, counts as silent, so the engine does not
  know that both arms are off when it clears the hold.
- Lower and release lowers a follower set one arm after the other (below).

XLeRobot has two boards too, but it is not a set: it is bound from a
terminal only.

## Lower from the window

In 0.4.0 "Lower and release" (`POST /v0/robots/{id}/park`) folded an SO-101,
real or simulated, that a Stop left holding, then turned its torque off. It
now lowers every type whose row carries `lower`, in one of two ways. Each arm
new here is a preview: not yet run on a real robot.

- **Lower and release** (`lower` `release`): the arm moves slowly to its rest
  pose, then its motors turn off. The SO-101 and SO-100 followers and the
  simulated SO-101, by the SO-101's fold; the two-arm SO-101 follower set,
  one arm after the other; and, each by its own driver, the Interbotix
  followers (the WidowX 250 S, the ViperX 300 S, the PincherX 100 and 150,
  the ReactorX 150 and 200, the WidowX 200 and 250, the ViperX 250 and 300)
  and the ROBOTIS OMX-F.
- **Lower** (`lower` `hold`): the arm moves slowly to its rest pose, and its
  own controller keeps holding it there while it has power: the Trossen
  WidowX AI, follower and leader, to its sleep pose, and the Kinova Gen3, 7
  and 6 joints, to the maker's Retract pose. Such an arm is folded but still
  powered. It stays stored `holding`, with `at_rest: true`, so Forget is
  still refused and the window still warns about a powered arm, until its
  owner switches it off and says so with "I've put it down". A run on it,
  just before its app is started, and a Lower that takes it over again
  clear `at_rest`.
- A type that holds after a Stop and whose row has no `lower` has no Lower
  (`409 no_park`): the OpenMANIPULATOR-X, the Koch v1.1 follower, the
  Elephant Robotics desktop arms, the LeKiwi and the YAM Pro follower.
  Support the arm, then switch it off. An OpenArm is
  lowered through the driver that holds it (see "Safety").

An arm its own driver lowers:

- The driver takes the arm over as it finds it, moving nothing, and plans its
  way to the rest pose before anything moves: every joint inside its limits,
  and the links past the elbow (on the Kinova, every link past the second
  joint) at least 1 cm (the Interbotix arms and the OMX-F) or 2 cm (the
  WidowX AI and the Kinova) above the surface the arm stands on; a link that
  starts lower than that may go at most 3 mm lower. Those are points of the
  maker's URDF, not the arm's own shape. A blocked way moves nothing, and the
  arm stays as it was: one that held still holds.
- The WidowX 250 S, the ViperX 300 S, the OMX-F and the WidowX AI go through
  a staged pose of the maker's when the direct way is blocked, so they may
  rise first. The other Interbotix arms and the Kinova take the direct way or
  none; on the Kinova a joint that turns without end is checked both ways
  round.
- Lower and release turns torque off only with no Stop since the move began
  and every joint read within 0.05 rad of its rest pose: the gripper first,
  then each joint from the wrist down, then every servo is read back. The arm
  may settle a little, and the gripper lets go of what it holds. For the
  OMX-F the maker doesn't say its home pose is safe with its motors off.
  Servos still on after the release end the job with `partly_released`:
  "Some of {robot}'s servos may still hold. Support the arm, then switch its
  power off."
- A Stop during a Lower holds the arm where it stopped, motors on; an
  Interbotix arm or an OMX-F found with its torque off and stopped before
  the Lower starts turning it on stays as it was. A Stop that comes after
  the driver connected and before the Lower begins stops it too: the Lower
  then sends nothing. That Stop itself is the driver's usual one: an
  Interbotix arm or an OMX-F taken over holding keeps each goal it was found
  with when that goal is within 30 ticks of where the joint reads, and gets
  it written where the joint reads otherwise (the gripper's too); the Kinova
  gets its own Stop, and a WidowX AI nothing while its controller holds it
  in idle mode, as it does once a connection ends, else a position goal
  where it reads. A Lower that does not get there in time holds where it is
  instead of pushing, and so does one that a servo fault or a read with no
  answer ends.
- An Interbotix arm or an OMX-F found with its torque off whose Lower is
  refused, or stopped, before its motors came on lies as it was, motors off,
  and its words say so ("It was stopped before its motors came on, so it
  lies as it was.", "It lies with its motors off; ..., so nothing was
  moved."). It is not stored as holding: the robot gets back what it had
  stored before the take-over, or `rest` when that was a hold, and the job's
  error carries `info.engaged: false`. From a terminal, `monorobot robot
  park` says "stopped before its motors came on: it lies as it was, motors
  off".
- When a driver says why it did not lower the arm, the job's error carries
  that sentence in `info.lower_words`, for example "The way to its sleep pose
  passes too close to the table, so it holds where it is."
- Before the driver connects, the helper that runs the Lower only checks
  that no other program holds the arm's serial port. It does not open the
  port itself: opening some boards' ports resets them. An arm added by its
  address is reached at its stored host, so the Lower moves whatever arm
  answers there. For the Kinova the helper is given the address alone, so it
  logs in with the factory login; with another login the arm is lowered from
  a terminal (`monorobot robot park` with `--kwarg=username=...` and
  `--kwarg=password=...`).

The two-arm follower set is lowered one arm after the other, never both at
once: each arm as the single SO-101 follower it is, by the same fold, the
right arm only once the left one is released. The set is stored at rest only
once both arms are folded with their torque off. A Stop, a cancel or a
failure on one arm leaves the arms not yet lowered holding, and a failure's
error names the arm in `info.setting`. A leader set holds nothing after a
Stop and has no Lower. From a terminal, `monorobot robot park` lowers one
arm, and refuses the set's own type: park each arm as `hf_so101_follower`
with its own port and calibration id.

"I've put it down" (`POST /v0/robots/{id}/released-by-hand`) clears a hold
on the person's word and moves nothing. It asks the motors first only where
it can: a simulated arm, and an arm of the SO-101 family through the
read-only probe on its port. A type with no probe and a robot added by its
address can't be asked, so their hold is cleared on that word alone: the
engine does not know that such an arm is off. A USB robot with no port
saved was counted as silent in 0.4.0; it is now refused as offline (`409
robot_offline`), since nobody asked its motors.

## Simulated arms

- **Kinematic twins of the Piper, the xArm 6, the xArm 7, the Lite 6, the FR3
  and the UR5e** (`sim_agilex_piper`, `sim_ufactory_xarm6`,
  `sim_ufactory_xarm7`, `sim_ufactory_lite6`, `sim_franka_fr3`,
  `sim_universal_robots_ur5e`). Simulated: they do not run the robot's own
  software. Each stands in for its real arm, with no hardware and no extra: an
  app made for that arm runs on it if it uses `move_joints`, `move_to_pose`,
  `move_to_home`, the tip's pose and (Piper, FR3) the gripper. The real
  drivers' other calls (`clear_errors()`, `power_on_and_release()`,
  `reset_after_stop()`, `recover_from_errors()`, ...) are not there. It moves
  by the arm's URDF (the xArm, Lite 6 and UR5e ones written from the makers'
  description files, without meshes) within the real driver's joint limits,
  at the real driver's default speeds, and takes only the speed and home
  settings its real driver takes. The FR3 twin's poses keep to the
  rectangular joint set, which the real FR3's `move_to_pose` does not. A stop
  freezes it where it is. Add one in the window like the simulated SO-101; `monorobot robot list`
  marks every simulated robot.

## Safety

- A robot with two arms may declare each arm's joint limits. Its own
  `move_joints` is checked against its main arm, and each arm view it hands
  out is checked against that arm's limits. Pepper's right arm view is now
  checked too.
- A new robot class, `LeggedHumanoidRobot`, for humanoids that walk on two
  legs under their maker's balance controller. Apps walk them by velocity
  (`move_base`, each call walks for at most 1 s), walk them straight to a
  point (`navigate_to`), stop them walking (`stop_base`), play the maker's
  named gestures (`gesture`, with the names in `gestures()`) and read each arm's joints (`get_left_arm`,
  `get_right_arm`; an app with `isolate: true`, the default, gets a dict
  `{"side", "joint_positions"}`); nothing moves a joint by angle. Every walking number is checked against the robot's declared
  ranges before it is sent. A Stop stops walking and leaves the robot
  standing: it never makes the robot go limp.
- The checks every driver must pass now cover a pair of arms: each arm is
  checked against its own limits, and the pair's own `move_joints` against
  both arms'.
- The SO-100 leader declares the SO-100's joint limits, so its `move_joints`
  past one is refused (none with `use_degrees=False`). The SO-101 leaders are
  unchanged: they declare no limits, as in 0.4.0.
- A robot whose motors turn off when commands stop can now hold where it is
  after a Stop: its driver keeps running, holding, after the app ends,
  whether the app closed or was killed. The hold lasts only while the
  computer and the driver keep running; if either stops, or the robot's
  cable is unplugged, the arm falls. Such a robot reads `holding` with
  `hold_needs_the_process: true`, refuses runs until it is lowered or
  released, is lowered by "Lower" (`POST /v0/robots/{id}/park`) through its
  driver, and is released by the new `POST /v0/robots/{id}/release`
  (health lists `release`) once the person says the arm is supported. A
  driver that ends sends `robots` `hold_lost`. From a terminal:
  `monorobot robot lower <type>` and `monorobot robot release <type>`. The
  OpenArm followers use it. The SO-101, SO-100, simulated SO-101 and YAM Pro
  do not: they end as in 0.4.0, but for a Stop during the SO-101 follower's
  fold (below).
- A Stop sent while an SO-101 follower folds at an app's end now always
  freezes it where it is, even when the fold's disconnect gets the bus
  first: the disconnect writes the freeze that Stop is owed before the bus
  closes. In 0.4.0 that Stop could find the bus closed and write nothing, so
  each motor kept the fold's last goal and a blocked arm kept pushing toward
  its rest pose. Every arm built on the SO-101 follower's driver has it: the
  SO-100 follower, each arm of a two-arm set, and the LeKiwi's and
  XLeRobot's arms.
- `monorobot robot park` in a terminal: Ctrl+C and a `kill` (SIGTERM) stop
  the arm from a thread of their own, never from the thread inside the
  driver, and the SO-101's park has this too. In 0.4.0 a Ctrl+C stopped it
  on the thread inside the fold, so one that landed inside a fold's bus
  packet had its own packets refused and the motors kept the fold's last
  goal, and a kill ended the park at once with no stop. Now each writes its
  hold, the helper says `stopped` and exits 70. A stop that comes while the
  driver still connects, when that connect then does not succeed, is
  `stopped` too (exit 70, not `connect_failed`): the arm was not taken over,
  and the terminal says "stopped before the arm was taken over, so it was
  not lowered".

## App environments

- A robot type that cannot work on this computer (today the YAM Pro pair
  on macOS and Linux, the Go2 EDU, Go2-W, G1 EDU and R1 EDU on Linux other
  than x86_64 and with Python 3.14, and the FR3 on macOS and on Linux other
  than x86_64, and Pepper and NAO on a Mac with an Intel chip, on Linux
  other than x86_64 and with Python 3.13 or later) adds no driver to an app's
  environment: the app is
  set up without it, with a message saying so, instead of failing. The
  install job's result names what was left out (`left_out`).
- A robot type's row (`GET /v0/robot-types` and the table's export) now
  carries `machines`, the machines its driver runs on: `["x86_64"]` for the
  FR3, an empty list for a type that runs on every machine.
- A robot type may also list its machines for one OS only (`machines_by_os`:
  the Go2 runs on any Mac, but on Linux x86_64 only) and name the Python it
  needs to be below (`python_below`: "3.14" for the Go2). The export carries
  both, last; `GET /v0/robot-types` is unchanged, its `works_on_this_os`
  already says the answer for this computer.
- A robot type's row (`GET /v0/robot-types` and the export) also carries
  `runs_on`, just before `preview`: where the type runs, to show as is, built
  from its OS columns and machines: `["Linux x86_64"]` for the FR3 and the
  Panda, `["macOS", "Linux x86_64"]` for the Go2, `["macOS", "Linux"]` for a
  type that runs on every machine of both. It says nothing of the Python
  version. Two more keys follow `preview`: `device_kwargs` and `lower` (see
  "For the engine service").
- The free disk asked for before a driver's first environment now follows
  each robot family's size hint.

## For the engine service

What the Lower and the two-arm sets add to the service. The changes for
robots added by their address, for holds that need the driver and for app
environments are in their sections above.

| Change | What it is |
|---|---|
| `GET /v0/robot-types`, and the table's export | Each row carries `device_kwargs`, the driver's settings that each name one device (`["port"]` for a USB type, but `["left_port", "right_port"]` for the two-arm SO-101 sets and XLeRobot; `["channel"]` for a CAN type, but `["right_channel", "left_channel"]` for the two-arm OpenArm followers; `[]` for a type added by its address or simulated), and `lower`, how the window lowers a type that holds after a Stop (`release`, `hold` or `null`), right after `preview` |
| `GET /v0/robots` | Each robot carries `at_rest`, `true` only while it holds folded at its rest pose and still powered, and `devices`, each arm of a two-arm set (`null` for a robot with one board) |
| `GET /v0/health` | Lists the words `lower_kinds` (rows carry `lower`, robots carry `at_rest`) and `robot_sets` (the engine makes, runs, calibrates and puts down two-arm sets) |
| `POST /v0/robots` | `ports`, one per arm, and `absorb` make a two-arm set; the answer carries `probes` |
| `POST /v0/robots/{id}/calibrate` | `device`, the arm of a set to calibrate: required for a set, refused for a robot with one board |
| `PATCH /v0/robots/{id}` | `swap_sides`, sent alone |
| `GET /v0/ports` | Each port's `setting`: which arm of a set it is, else `null` |
| `POST /v0/robots/{id}/park` | For a `hold` type the job's result carries `held_by: "controller"`; a set's steps are `left`, `right` and `release`; a failed Lower's error carries the driver's own reason, when it gave one, in `info.lower_words` and, for a set, the arm in `info.setting`; the job fails with `partly_released` when a release left some motors on (the robot then reads `hold_unknown`, with that reason) |
| `POST /v0/robots/{id}/released-by-hand` | `409 robot_offline` for a USB robot with no port saved; for a set, `info.setting` names the arm that is out or still answers |
| A robot's `setup` | `reason` `in_set`, for a single arm whose board a set claims: it reads `offline` and never runs |

The full rules are in [monorobot/serve/README.md](../monorobot/serve/README.md),
sections "Two-arm sets", "`POST /v0/robots/{id}/park`", "Lowering a set" and
"`POST /v0/robots/{id}/released-by-hand`".
