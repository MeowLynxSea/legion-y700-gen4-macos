// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

// NativeGopDisplay registers a second service for DP even without a monitor.
// The role identifies that service. "external" can also be true on the panel.
// The caller owns the returned service and must call IOObjectRelease.
static inline io_service_t eldenCopyInternalDisplay(void) {
    io_iterator_t iterator = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("NativeGopDisplay"),
                                     &iterator) != KERN_SUCCESS) {
        return IO_OBJECT_NULL;
    }

    io_service_t panel = IO_OBJECT_NULL;
    unsigned legacyCount = 0;
    io_service_t service;
    while ((service = IOIteratorNext(iterator)) != IO_OBJECT_NULL) {
        CFTypeRef role = IORegistryEntryCreateCFProperty(service, CFSTR("NativeGopDisplayRole"), NULL, 0);
        if (role) {
            CFRelease(role);
            IOObjectRelease(service);
            continue;
        }

        CFTypeRef messages = IORegistryEntryCreateCFProperty(
            service, CFSTR("sm8750-display-power-messages"), NULL, 0);
        if (messages) {
            bool marked = CFEqual(messages, kCFBooleanTrue);
            CFRelease(messages);
            if (marked) {
                if (panel) IOObjectRelease(panel);
                IOObjectRelease(iterator);
                return service;
            }
        } else if (++legacyCount == 1) {
            // Older drivers have a single panel and no capability marker.
            panel = service;
            continue;
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(iterator);
    if (legacyCount > 1) {
        IOObjectRelease(panel);
        return IO_OBJECT_NULL;
    }
    return panel;
}
