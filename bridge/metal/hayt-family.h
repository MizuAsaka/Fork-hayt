#pragma once
#import <Metal/Metal.h>
static int hayt_family(id<MTLDevice> gpu)
{
    if (!gpu) return 0;
    for (int family = 1011; family >= 1001; --family)
        if ([gpu supportsFamily:(MTLGPUFamily)family]) return family;
    return 0;
}
