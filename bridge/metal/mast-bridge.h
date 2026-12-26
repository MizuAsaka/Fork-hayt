// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Runtime glue for running Hayt's ARM64 Metal bridge as an external Mast
// MBI ABI v1 plugin (`hayt_metal_mast.dll` -> `hayt_metal_call`).
// Included from bridge-init.h after `macdrv` and `metal_view` are declared.
#pragma once

#include "mast-abi.h"

static const hayt_mbi_host *g_mast_host = NULL;
static uint64_t g_mast_hwnd = 0;

static void mast_resolve_cache_path(const char *src, char *out, size_t cap)
{
    if (!out || cap == 0) return;
    if (src && src[0] == '/') {
        if (src != out) {
            size_t n = strlen(src);
            if (n >= cap) n = cap - 1;
            memmove(out, src, n);
            out[n] = '\0';
        }
        return;
    }
    if (g_mast_host && g_mast_host->mac_path && src && src[0]) {
        uint16_t wbuf[512];
        size_t i = 0;
        const unsigned char *s = (const unsigned char *)src;
        while (s[i] && i + 1 < sizeof(wbuf) / sizeof(wbuf[0])) {
            wbuf[i] = (uint16_t)s[i];
            i++;
        }
        wbuf[i] = 0;
        char resolved[512];
        resolved[0] = '\0';
        size_t got = g_mast_host->mac_path(wbuf, resolved, sizeof(resolved));
        if (got > 0 && got <= sizeof(resolved) && resolved[0] == '/') {
            size_t n = strlen(resolved);
            if (n >= cap) n = cap - 1;
            memcpy(out, resolved, n);
            out[n] = '\0';
            return;
        }
    }
    if (g_mast_host && g_mast_host->cache_folder) {
        char folder[512];
        folder[0] = '\0';
        size_t got = g_mast_host->cache_folder(folder, sizeof(folder));
        if (got > 0 && got <= sizeof(folder) && folder[0] == '/') {
            size_t n = strlen(folder);
            if (n >= cap) n = cap - 1;
            memcpy(out, folder, n);
            out[n] = '\0';
            return;
        }
    }
    out[0] = '\0';
}
