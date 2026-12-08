# monorobot on Linux

A robot's USB serial port belongs to root and the `dialout` group, so a new account can't open it. Robot App
Store's Linux package installs a rule that opens the robots' boards to the account at the screen, and its
command line tool needs nothing more there (see [Connect your robot](https://convexrobotics.ai/docs/desktop/connect/)).
Over SSH, add your account to dialout with `sudo usermod -aG dialout $USER`, then log out and back in. From a copy of the
source without the app, give access to the robots' boards only, once, from the folder that holds your copy, then
plug the robot in again:

```bash
sudo bash scripts/linux/setup-usb-access.sh
```

The script installs `/etc/udev/rules.d/70-robot-app-store.rules` for the SO-101, AL5D and Create 2 USB chips only (mode
0660, never open to every account). `--remove` takes it out again. Over SSH, add `--dialout`, then log out and
back in.

Name an arm by its `/dev/serial/by-id/` name, which stays the same when you plug it into another socket.
`ls -l /dev/serial/by-id/` lists the arms. Never use `/dev/ttyACM0`: that is whichever arm was plugged in first.
Don't install the chip maker's CH343 driver for the SO-101: it renames the arm where the port list never looks.
Microphones and speakers need PortAudio (`sudo apt install libportaudio2`). Run apps from a terminal where no
ROS 2 or conda setup is active: their `PYTHONPATH` and `LD_LIBRARY_PATH` point the app at packages built for
another Python.

To run an app from the store, bind the arm by that name once per machine, for every app that uses it:

```bash
monorobot robot bind hf_so101_follower \
  --kwarg port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'
```
