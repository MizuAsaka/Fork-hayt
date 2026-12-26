// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Clean-room minimal ABI-only C struct declarations matching Mast's public
// MBI ABI v1 layout so Hayt's Metal bridge can be loaded as an external native
// arm64 bridge plugin without vendoring or depending on AGPL-3.0 headers.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define HAYT_MBI_ABI_VERSION 1

enum {
    HAYT_MBI_OK = 0,
    HAYT_MBI_FAILED = -1,
    HAYT_MBI_READ = 1,
    HAYT_MBI_WRITE = 2,
};

typedef uint64_t hayt_mbi_hwnd;
typedef int32_t hayt_mbi_status;

typedef struct hayt_mbi_export {
    const char *name;
    void *function;
    const char *types;
    const void *const *refs;
    uint32_t ordinal;
} hayt_mbi_export;

typedef struct hayt_mbi_module {
    const char *name;
    const hayt_mbi_export *exports;
    size_t export_count;
    const char *version;
} hayt_mbi_module;

typedef struct hayt_mbi_window {
    uint32_t size;
    int32_t width;
    int32_t height;
    int32_t screen_x;
    int32_t screen_y;
    uint32_t visible;
    uint32_t active;
    uint32_t full_screen;
    uint32_t occluded;
    uint32_t top_level;
    double backing_scale;
    int32_t outer_x;
    int32_t outer_y;
    int32_t outer_width;
    int32_t outer_height;
    uint32_t display;
} hayt_mbi_window;

typedef struct hayt_mbi_host {
    uint32_t abi_version;
    uint32_t size;

    /* Slots 0..6: guest memory helpers */
    void *read;
    void *write;
    void *map;
    hayt_mbi_status (*expose)(const void *at, size_t size, uint32_t access);
    void (*conceal)(const void *at, size_t size);
    void *allocate;
    void *release;

    /* Slots 7..16: functions, objects, threads, last-error */
    void *add_interfaces;
    void *expose_object;
    void *function_for_program;
    void *export_for_program;
    void *describe_program_function;
    void *call_program;
    void *thread_attach;
    void *thread_detach;
    void *get_last_error;
    void *set_last_error;

    /* Slots 17..25: waitable handles */
    void *object_open;
    void *event_create;
    void *semaphore_create;
    void *event_set;
    void *event_reset;
    void *semaphore_release;
    void *object_wait;
    void *object_close;
    void *handle_close;

    /* Slots 26..33: windows and Metal layers */
    hayt_mbi_status (*window_info)(hayt_mbi_hwnd window, hayt_mbi_window *out);
    void *(*window_layer)(hayt_mbi_hwnd window);
    hayt_mbi_status (*layer_configure)(hayt_mbi_hwnd window, const void *config);
    void *window_events;
    void *window_events_end;
    void *window_full_screen;
    void *window_resize;
    void *wait_for_refresh;

    /* Slots 34..35: displays */
    void *display_info;
    void *display_mode;

    /* Slots 36..41: program & paths */
    size_t (*cache_folder)(char *to, size_t room);
    size_t (*program_path)(char *to, size_t room);
    size_t (*program_name)(char *to, size_t room);
    size_t (*setting)(const char *name, char *to, size_t room);
    size_t (*mac_path)(const uint16_t *path, char *to, size_t room);
    void *program_export;

    /* Slots 42..43: logging */
    void (*log)(int32_t level, const char *message);
    int (*log_wanted)(int32_t level);
} hayt_mbi_host;

typedef struct hayt_mbi_bridge {
    uint32_t abi_version;
    uint32_t size;
    const char *name;
    const char *version;
    const char *license;
    const hayt_mbi_module *modules;
    size_t module_count;
    const void *interfaces;
    size_t interface_count;
    hayt_mbi_status (*process_attach)(const hayt_mbi_host *host);
    void (*process_detach)(void);
    const void *structures;
    size_t structure_count;
} hayt_mbi_bridge;

#if defined(__LP64__)
_Static_assert(offsetof(hayt_mbi_host, expose) == 32, "MBI host expose offset mismatch");
_Static_assert(offsetof(hayt_mbi_host, window_info) == 216, "MBI host window_info offset mismatch");
_Static_assert(offsetof(hayt_mbi_host, window_layer) == 224, "MBI host window_layer offset mismatch");
_Static_assert(offsetof(hayt_mbi_host, cache_folder) == 296, "MBI host cache_folder offset mismatch");
_Static_assert(offsetof(hayt_mbi_host, mac_path) == 328, "MBI host mac_path offset mismatch");
_Static_assert(offsetof(hayt_mbi_window, backing_scale) == 40, "MBI window backing_scale offset mismatch");
_Static_assert(sizeof(hayt_mbi_window) == 72, "MBI window struct size mismatch");
#endif
