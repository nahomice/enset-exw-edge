# H0 toolchain check — incomplete

Windows host, 2026-12-20 (session date), checkout `e52c645` (`git log --oneline -10`).

- `Get-Command quartus_sh,quartus_pgm,jtagconfig,vsim,iverilog,verilator,i++ -ErrorAction SilentlyContinue` resolved only `C:\intelFPGA\18.1\modelsim_ase\win32aloem\vsim.exe`.
- `vsim -version`: ModelSim ALTERA STARTER EDITION 10.5b. Simulation and license operation are unverified.
- `C:\intelFPGA\18.1` contains ModelSim but no Quartus or HLS directory. `C:\intelFPGA_lite` was absent. Other install locations remain possible. Quartus edition, version, license and Cyclone V support: unknown.
- `fpga/hls/toy_mac/toy_mac.cpp` exists. Toy build not run; locate the compiler before deciding HLS versus SystemVerilog.
- USB-Blaster driver, board power and JTAG enumeration: unknown. Verify board pins against the manual and schematic before compiling, programming and observing LED blink. None of those steps has been completed here.
