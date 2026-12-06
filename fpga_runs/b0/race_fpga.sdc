create_clock -name clk50 -period 20.000 [get_ports FPGA_CLK1_50]
create_clock -name rclk -period 5.000 [get_nets {rclk}]
set_clock_groups -asynchronous -group {clk50} -group {rclk}
derive_clock_uncertainty
set_false_path -from [get_ports {KEY[*] SW[*]}]
set_false_path -to [get_ports {LED[*]}]
