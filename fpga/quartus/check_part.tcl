# Read the installed device database only. No project, pin assignment or compilation.
package require ::quartus::device
set target 5CSEMA5F31C6
set parts [get_part_list -family "Cyclone V"]
if {[lsearch -exact -nocase $parts $target] < 0} {
    puts stderr "FAIL: $target not listed. Related entries: [lsearch -all -inline -glob $parts *5CSEMA5F31*]"
    exit 1
}
puts "PASS: $target / [get_part_info -family $target]"
