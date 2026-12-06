/*
 * gui.h — SalmonNet Console (the master's FLTK interface).
 *
 * Only the master gets a GUI: it shows every current game on the
 * network with per-game engine statistics, manages the worker fleet
 * (enrolment, keys, kick/probe), and edits every setting that used to
 * live in config.yml's `salmon:` section plus the engine profile pushed
 * to workers.  The GUI runs on the main thread; the bot loop runs in a
 * pthread and they communicate through g_cfg / g_netcfg (mutex-guarded)
 * and the command flags below.
 *
 * Builds without FLTK fall back to a headless master (SALMONBOT_NO_GUI).
 */
#ifndef SALMONBOT_GUI_H
#define SALMONBOT_GUI_H

#ifdef __cplusplus
extern "C" {
#endif

/* command flags raised by the GUI, polled by the master loop (main.c) */
extern volatile int g_gui_cmd_broadcast;   /* "Apply to network" pressed */
extern volatile int g_gui_cmd_quit;       /* window closed — shut down  */

#ifdef __cplusplus
}
#endif

#ifdef SALMONBOT_HAVE_GUI
#ifdef __cplusplus
extern "C" {
#endif

/* returns 1 when a display is reachable and FLTK can open windows */
int gui_init_ok(void);
/* blocks in Fl::run() until the console window is closed; exit code */
int gui_run(void);

#ifdef __cplusplus
}
#endif
#endif /* SALMONBOT_HAVE_GUI */
#endif /* SALMONBOT_GUI_H */
