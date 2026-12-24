# ModelSim / Questa S1 simulation script. Run from fpga/sim:
#   vsim -c -do run_sim.do
# Requires S1 vectors first:
#   .\.venv\Scripts\python.exe scripts\make_requant_vectors.py
# Fails with non-zero exit code on compile error, runtime error, missing PASS, or $fatal.
onerror { quit -f -code 1 }
if {[file exists work]} { vdel -lib work -all }
vlib work
if {[catch {exec vlog -sv ../rtl/requantize.sv ../rtl/mac_unit.sv ../tb/tb_requantize.sv ../tb/tb_mac_unit.sv} msg]} {
  puts stderr $msg
  puts stderr "run_sim.do: FAIL (vlog)"
  quit -f -code 1
}
puts $msg

set specs [list \
  [list tb_requantize [expr {[info exists ::env(EXW_RQ_VEC)] ? $::env(EXW_RQ_VEC) : "out/s1/requant.mem"}]] \
  [list tb_mac_unit   [expr {[info exists ::env(EXW_MAC_VEC)] ? $::env(EXW_MAC_VEC) : "out/s1/mac.mem"}]] \
]

foreach spec $specs {
  set tb  [lindex $spec 0]
  set vec [lindex $spec 1]
  set log "out/s1_${tb}.log"
  file delete -force $log
  set status [catch {exec vsim -c work.$tb +VEC=$vec -onfinish stop -do "run -all; quit -f" -l $log} sim_out]
  puts $sim_out
  if {![file exists $log]} {
    puts stderr "run_sim.do: FAIL ($tb missing log $log)"
    quit -f -code 1
  }
  set fh [open $log r]
  set body [read $fh]
  close $fh
  if {$status != 0
      || ![regexp -line "^# ${tb}: PASS " $body]
      || ![regexp -line "^# Errors: 0," $body]
      || [regexp -line "^# \\*\\* Fatal:" $body]} {
    puts stderr "run_sim.do: FAIL ($tb did not pass cleanly; see $log)"
    quit -f -code 1
  }
}

puts "run_sim.do: PASS (tb_requantize, tb_mac_unit)"
quit -f -code 0
