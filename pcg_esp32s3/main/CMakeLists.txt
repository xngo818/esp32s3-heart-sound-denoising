idf_component_register(
    SRCS "main.cc" "pcg_inference.cc" "led_off.c" "../../heart_sound_replay/replay.c"
    INCLUDE_DIRS "." "../../heart_sound_replay" "../../pcg_d02/results"
    PRIV_REQUIRES esp_timer esp_rom esp_driver_rmt esp_driver_usb_serial_jtag heap)
