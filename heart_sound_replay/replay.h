#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Run one two-second clip. All serial output is outside the timed callbacks.
void replay_once(void (*print_line)(const char *));
// Dump a completed run after its timing window. Called from the same task.
void replay_dump(void (*print_line)(const char *));

#ifdef __cplusplus
}
#endif
