idf_component_register(
    SRCS "main.cc" "dsp.cc" "stream.cc" "benchmark.cc" "probe.cc" "../../pcg_esp32s3/main/pcg_inference.cc"
         "../../pcg_esp32s3/main/led_off.c" "../../heart_sound_replay/replay.c"
    INCLUDE_DIRS "." "../../pcg_esp32s3/main" "../../heart_sound_replay" "../../pcg_d02/results"
    PRIV_REQUIRES esp_timer esp_rom esp_driver_rmt esp_driver_usb_serial_jtag heap)
