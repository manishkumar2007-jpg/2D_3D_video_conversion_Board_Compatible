# ==============================================================================
# Vivado Automated Tcl Script: Build Neuromorphic 3D Overlay for PYNQ-Z2
# Target Device: xc7z020clg400-1 (AMD Xilinx PYNQ-Z2)
# ==============================================================================

set project_name "pynq_neuro_3d"
set project_dir "./vivado_project"
set part_number "xc7z020clg400-1"

puts "\n[INFO] Creating Vivado Project for PYNQ-Z2..."
create_project -force $project_name $project_dir -part $part_number

# Set Board Part for PYNQ-Z2
set_property board_part tul-ce:pynq-z2:part0:1.0 [current_project]

# Add Neuromorphic 3D HLS IP Repository
set_property ip_repo_paths [list ./vitis_hls/ip_export] [current_project]
update_ip_catalog

# Create Block Design
create_bd_design "neuro_3d_bd"

# 1. Add Zynq Processing System (PS)
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7_0
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable" }  [get_bd_cells ps7_0]

# 2. Add Neuromorphic 3D IP Core
create_bd_cell -type ip -vlnv user.org:user:neuro_3d_core:1.0 neuro_3d_ip

# 3. Add Video In / Out Blocks (HDMI RX to HDMI TX)
create_bd_cell -type ip -vlnv digilentinc.com:ip:dvi2rgb:2.0 hdmi_rx
create_bd_cell -type ip -vlnv digilentinc.com:ip:rgb2dvi:1.4 hdmi_tx

# Connect Clocks and Resets
connect_bd_net [get_bd_pins ps7_0/FCLK_CLK0] [get_bd_pins neuro_3d_ip/ap_clk]
connect_bd_net [get_bd_pins ps7_0/FCLK_RESET0_N] [get_bd_pins neuro_3d_ip/ap_rst_n]

# Connect Video Stream (HDMI In -> Neuro 3D IP -> HDMI Out)
connect_bd_intf_net [get_bd_intf_pins hdmi_rx/RGB] [get_bd_intf_pins neuro_3d_ip/stream_in]
connect_bd_intf_net [get_bd_intf_pins neuro_3d_ip/stream_out] [get_bd_intf_pins hdmi_tx/RGB]

# Auto-connect AXI-Lite Control Bus to Zynq ARM Processor
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master "/ps7_0/M_AXI_GP0" intc_ip "New AXI Interconnect" Clk_x  "Auto" Clk_master "Auto" Clk_slave "Auto" }  [get_bd_intf_pins neuro_3d_ip/s_axi_CTRL_BUS]

# Regenerate and validate
regenerate_bd_layout
validate_bd_design
save_bd_design

# Create HDL Wrapper
set wrapper_file [make_wrapper -files [get_files [get_property name [current_bd_design]].bd] -top]
add_files -norecurse $wrapper_file
update_compile_order -fileset sources_1

# Run Synthesis and Implementation to Generate Bitstream
puts "\n[INFO] Launching Implementation and Bitstream Generation..."
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# Copy outputs for PYNQ deployment
file copy -force "$project_dir/$project_name.runs/impl_1/neuro_3d_bd_wrapper.bit" "./neuro_3d.bit"
file copy -force "$project_dir/$project_name.gen/sources_1/bd/neuro_3d_bd/hw_handoff/neuro_3d_bd.hwh" "./neuro_3d.hwh"

puts "\n[SUCCESS] Bitstream generated: neuro_3d.bit and neuro_3d.hwh ready for PYNQ-Z2!"

