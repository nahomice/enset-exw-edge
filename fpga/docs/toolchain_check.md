# H0 toolchain check — host checked, board pending

## 2026-12-21 — Windows, starting at 2349131

- `C:\intelFPGA_lite\18.1\quartus\bin64\quartus_sh.exe --version`: Prime Lite 18.1.0 build 625.
  Approved for this probe in place of the planned 23.1.
- `quartus_sh -t fpga/quartus/check_part.tcl`: PASS, 5CSEMA5F31C6 / Cyclone V.
  Query only. The first project compile requires G3 approval.
- `vsim -version`: ModelSim ALTERA Starter 10.5b at the path below.
  `C:\iverilog\bin\iverilog.exe -V`: Icarus 12.0 (devel). Simulation and license operation unknown.
- Intel HLS 18.1.0 build 625 failed the toy setup and compile. See `../hls/README.md`.
- The user confirms DE1-SoC in the lab; power, JTAG, USB-Blaster and LED check pending.
  The supplied `DE1_UserManual_v1017.pdf` is the DE1 Cyclone II manual (printed p. 5).
  Pin verification: TODO, obtain DE1-SoC manual and schematic; existing QSF pins untrusted.
- User reports USB and DC inline meters available; no measurements yet.

## Prior discovery (superseded)

Windows host, 2026-12-20 (session date), checkout `e52c645` (`git log --oneline -10`).

- `Get-Command quartus_sh,quartus_pgm,jtagconfig,vsim,iverilog,verilator,i++ -ErrorAction SilentlyContinue` resolved only `C:\intelFPGA\18.1\modelsim_ase\win32aloem\vsim.exe`.
- `vsim -version`: ModelSim ALTERA STARTER EDITION 10.5b. Simulation and license operation are unverified.
- `C:\intelFPGA\18.1` contains ModelSim but no Quartus or HLS directory. `C:\intelFPGA_lite` was absent. Other install locations remain possible. Quartus edition, version, license and Cyclone V support: unknown.
- `fpga/hls/toy_mac/toy_mac.cpp` exists. Toy build not run; locate the compiler before deciding HLS versus SystemVerilog.
- USB-Blaster driver, board power and JTAG enumeration: unknown. Verify board pins against the manual and schematic before compiling, programming and observing LED blink. None of those steps has been completed here.
