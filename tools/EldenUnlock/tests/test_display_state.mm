// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "EldenDisplayState.h"
#include "EldenFaceStartup.h"
#include <IOKit/IOKitLib.h>
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <set>

// Run the production selector against an ordered registry, including ownership.
static NSArray<NSDictionary *> *displays;
static std::set<io_object_t> owned;
static unsigned cursor;
static constexpr io_iterator_t displayIterator = 100;

static kern_return_t matchDisplays(const char *name, io_iterator_t *iterator) {
    assert(!strcmp(name, "NativeGopDisplay"));
    if (!displays) return KERN_FAILURE;
    cursor = 0;
    *iterator = displayIterator;
    owned.insert(*iterator);
    return KERN_SUCCESS;
}

static io_service_t nextDisplay(io_iterator_t iterator) {
    assert(owned.count(iterator) && iterator == displayIterator);
    if (cursor == displays.count) return IO_OBJECT_NULL;
    owned.insert(++cursor);
    return cursor;
}

static CFTypeRef property(io_service_t service, CFStringRef key) {
    assert(owned.count(service));
    return CFBridgingRetain(displays[service - 1][(__bridge NSString *)key]);
}

#define IOServiceMatching(name) (name)
#define IOServiceGetMatchingServices(port, name, iterator) matchDisplays(name, iterator)
#define IOIteratorNext(iterator) nextDisplay(iterator)
#define IORegistryEntryCreateCFProperty(service, key, allocator, options) property(service, key)
#define IOObjectRelease(service) assert(owned.erase(service) == 1)
#include "../../EldenInternalDisplay.h"
#undef IOObjectRelease
#undef IORegistryEntryCreateCFProperty
#undef IOIteratorNext
#undef IOServiceGetMatchingServices
#undef IOServiceMatching

static void testPanelSelection() {
    NSString *capability = @"sm8750-display-power-messages";
    NSString *power = @"sm8750-display-power";
    NSDictionary *dp = @{@"NativeGopDisplayRole": @"external", @"external": @YES};
    NSDictionary *on = @{capability: @YES, @"external": @YES, power: @YES};
    NSDictionary *off = @{capability: @YES, power: @NO};
    NSDictionary *legacy = @{power: @YES};
    auto check = [&](NSArray *registry, io_service_t expected, bool ready) {
        displays = registry;
        auto selected = eldenCopyInternalDisplay();
        assert(selected == expected);
        id value = selected ? displays[selected - 1][power] : nil;
        assert(elden_unlock::displayReady(value, @{@"sm8750-policy-power-sleep-pending": @0}) == ready);
        if (selected) assert(owned.erase(selected) == 1);
        assert(owned.empty());
    };
    check(@[dp, on], 2, true);
    check(@[on, dp], 1, true);
    check(@[legacy, dp, off], 3, false);
    check(@[dp, @{capability: @YES}], 2, false);
    check(@[dp, legacy], 2, true);
    check(@[dp], 0, false);
    check(@[@{@"NativeGopDisplayRole": @"external", capability: @YES, power: @YES}], 0, false);
    check(@[@{capability: @NO, power: @YES}], 0, false);
    check(@[legacy, legacy], 0, false);
    check(@[], 0, false);
    check(nil, 0, false);
    puts("PASS: internal panel selection, external-first ordering, power and service ownership");
}

static void testLoginFaceStartup() {
    using namespace elden_unlock;
    int scans, pauses;
    auto run = [&](int first, int second, double duration, int cancelAt, int blockedAt, double delay=0.1) {
        scans = pauses = 0;
        double now = 0;
        return loginFaceScan([&] {
            now += duration;
            return ++scans == 1 ? first : second;
        }, [&] { return pauses < cancelAt; }, [&] { return scans + pauses >= blockedAt; },
        [&] { return now; }, [&] { ++pauses; now += delay; });
    };
    for (int rc : {20,21}) {
        assert(run(rc,0,0.2,9,9)==0 && scans==2 && pauses==4);
        assert(run(rc,rc,0.2,9,9)==rc && scans==2);
        assert(run(rc,24,0.2,9,9)==24 && scans==2);
        assert(run(rc,0,3.0,9,9)==rc && scans==1 && !pauses);
        assert(run(rc,0,0.2,9,9,0.6)==rc && scans==1);
        assert(run(rc,0,0.2,0,9)==26 && !scans);
        assert(run(rc,0,0.2,2,9)==26 && scans==1 && pauses==2);
        assert(run(rc,0,0.2,4,9)==26 && scans==1 && pauses==4);
        assert(run(rc,0,0.2,9,0)==kCameraBlocked && !scans);
        assert(run(rc,0,3.0,9,1)==kCameraBlocked && scans==1 && !pauses);
        assert(run(rc,0,0.2,9,3)==kCameraBlocked && scans==1);
        assert(run(rc,rc,0.2,9,6)==kCameraBlocked && scans==2);
    }
    for (int rc : {0,22,23,24,25,26,99})
        assert(run(rc,0,0.2,9,9)==rc && scans==1 && !pauses);
    puts("PASS: bounded login face startup, cancellation, driver quarantine and recognition results");
}

int main() { @autoreleasepool {
    testPanelSelection();
    testLoginFaceStartup();
    using elden_unlock::displayReady;
    NSString *hold=@"sm8750-policy-usb-sleep-hold";
    NSString *pending=@"sm8750-policy-power-sleep-pending";
    NSString *seq=@"sm8750-policy-power-sleep-seq";
    NSDictionary *boot=@{hold:@NO};
    assert(displayReady(@YES,boot));
    assert(displayReady(@1,@{hold:@YES}));
    assert(!displayReady(@NO,boot));
    assert(!displayReady(nil,boot));
    assert(!displayReady(@YES,nil));
    assert(!displayReady(@YES,@{}));
    assert(!displayReady(@YES,@{hold:@"0"}));
    assert(!displayReady(@YES,@{hold:@NO,pending:@1}));
    assert(!displayReady(@YES,@{hold:@NO,pending:@7,seq:@7}));
    assert(!displayReady(@YES,@{hold:@NO,seq:@7}));
    assert(!displayReady(@YES,@{hold:@NO,pending:@"0"}));
    assert(!displayReady(@NO,@{pending:@0,seq:@7}));
    assert(displayReady(@YES,@{pending:@0,seq:@7}));
    puts("PASS: first login, sleep pending, wake, display off and incomplete policy");
} }
