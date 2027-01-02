// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <zlib.h>

#define IN
#define OUT
#define STATIC static
#define CONST const
#define VOID void
#define ZeroMem(p, n) memset(p, 0, n)
#define CopyMem memcpy
#define CompareMem memcmp
#define AsciiStrCmp strcmp
#define EFI_ERROR(status) ((status) != EFI_SUCCESS)
#define UniXNULog(...)
#define MenuCheckpoint(...)
enum { FALSE, TRUE };
enum { EFI_SUCCESS, EFI_DEVICE_ERROR, EFI_UNSUPPORTED, EFI_INVALID_PARAMETER, EFI_NOT_FOUND };
typedef uint8_t UINT8, BOOLEAN;
typedef uint32_t UINT32, EFI_STATUS;
typedef int32_t INT32;
typedef uint64_t EFI_LBA;
typedef size_t UINTN;
typedef ptrdiff_t INTN;
typedef char CHAR8;
typedef enum { UniXNUThemePicker, UniXNUThemeMinimal } UNIXNU_THEME;
typedef struct { const char *Id, *Confirm; } UNIXNU_ENTRY;
typedef struct { BOOLEAN ReadOnly; UINT32 BlockSize; EFI_LBA LastBlock; } MEDIA;
typedef struct { MEDIA *Media; } EFI_BLOCK_IO_PROTOCOL;
typedef struct {
    EFI_BLOCK_IO_PROTOCOL *Volume;
    UINT32 MenuSourceCrc;
    UINTN EntryCount, DefaultIndex;
    UNIXNU_ENTRY Entries[4];
    INTN Timeout;
    UNIXNU_THEME Theme;
    UINT8 RememberLast, Lang, Invert;
} UNIXNU_CONFIG;

// Upstream guard and handoff interfaces. CI runs from the board patch alone.
typedef UINT32 stage0_u32;
enum { STAGE0_ID_NONE, STAGE0_ID_ANDROID, STAGE0_ID_MACOS, STAGE0_ID_LINUX };
#define BOOT_INSTALLER_ENTRY "installer"
#define BOOT_LAST_OS_SLOT 2U
#define BOOT_GUARD_SLOT_BYTES 4096U
#define BOOT_GUARD_RECORD_BYTES 64U
#define BOOT_GUARD_RECORD_BODY 60U
#define boot_guard_crc32(p, n) crc32(0, p, n)
struct boot_guard_io {
    int (*read)(void *, unsigned, UINT8 *);
    int (*write)(void *, unsigned, const UINT8 *);
    void *ctx;
};
static void boot_guard_put32(UINT8 *p, UINT32 value) { memcpy(p, &value, sizeof(value)); }
static UINT32 boot_guard_get32(const UINT8 *p)
{
    UINT32 value;
    memcpy(&value, p, sizeof(value));
    return value;
}
static int boot_last_os_is_valid_id(UINT8 os) { return os >= STAGE0_ID_ANDROID && os <= STAGE0_ID_LINUX; }
static const char *boot_target_id(stage0_u32 os)
{
    static const char *ids[] = { NULL, "android", "macos", "linux" };
    return boot_last_os_is_valid_id(os) ? ids[os] : NULL;
}
static unsigned boot_entry_os_id(const char *id)
{
    for (unsigned os = STAGE0_ID_ANDROID; os <= STAGE0_ID_LINUX; os++) {
        if (!strcmp(id, boot_target_id(os))) return os;
    }
    return STAGE0_ID_NONE;
}

static MEDIA espMedia = { .ReadOnly = TRUE };
static MEDIA nvramMedia = { .BlockSize = 512, .LastBlock = 39 };
static EFI_BLOCK_IO_PROTOCOL esp = { &espMedia }, nvram = { &nvramMedia };
static UINT8 slots[5][BOOT_GUARD_RECORD_BYTES];
static unsigned writes, unreadable, lastOs;
static BOOLEAN missing, tornWrite;
static INTN mConfiguredTimeout;
static int tomlSaves;
static EFI_STATUS tomlStatus;
#define ErhaiLastOsRead() lastOs
#define SaveTomlPrefs(...) (tomlSaves++, tomlStatus)

static int readSlot(void *ctx, unsigned slot, UINT8 *data)
{
    assert(ctx == &nvram && slot >= 3 && slot <= 4);
    if (slot == unreadable) return -1;
    memcpy(data, slots[slot], sizeof(slots[slot]));
    return 0;
}

static int writeSlot(void *ctx, unsigned slot, const UINT8 *data)
{
    assert(ctx == &nvram && slot >= 3 && slot <= 4);
    writes++;
    memcpy(slots[slot], data, tornWrite ? 16 : sizeof(slots[slot]));
    return 0;
}

static EFI_STATUS ErhaiGuardInit(struct boot_guard_io *io)
{
    if (missing) return EFI_NOT_FOUND;
    *io = (struct boot_guard_io){ readSlot, writeSlot, &nvram };
    return EFI_SUCCESS;
}

static int gEfiBlockIoProtocolGuid;
static EFI_STATUS handleProtocol(void *volume, int *guid, void **block)
{
    assert(volume == &esp && guid == &gEfiBlockIoProtocolGuid);
    *block = volume;
    return EFI_SUCCESS;
}
static struct { EFI_STATUS (*HandleProtocol)(void *, int *, void **); } services = { handleProtocol };
#define gBS (&services)
#include "MenuPrefs.h"

static UNIXNU_CONFIG reloadMenu(UNIXNU_CONFIG config)
{
    mConfiguredTimeout = config.Timeout;
    LoadMenuPrefs(&config);
    ErhaiApplyRememberedDefault(&config);
    assert(mConfiguredTimeout == config.Timeout);
    return config;
}

int main(void)
{
    UNIXNU_CONFIG initial = {
        .Volume = &esp, .MenuSourceCrc = 42, .EntryCount = 4, .Timeout = 3,
        .Entries = { {"macos", NULL}, {"android", NULL}, {"linux", NULL}, {"installer", NULL} }
    };
    UNIXNU_CONFIG config = reloadMenu(initial);
    assert(config.Timeout == 3 && writes == 0);
    assert(UniXNUConfigSavePrefs(&config, "linux", FALSE, 8, UniXNUThemeMinimal, 1, TRUE) == EFI_SUCCESS);
    assert(config.DefaultIndex == 2 && config.Timeout == 8 && mConfiguredTimeout == 8);
    assert(writes == 1 && tomlSaves == 0 && MenuPrefsValid(slots[3]));
    config = reloadMenu(initial);
    assert(config.DefaultIndex == 2 && config.Timeout == 8 && !config.RememberLast);
    assert(config.Theme == UniXNUThemeMinimal && config.Lang == 1 && config.Invert);

    UNIXNU_CONFIG edited = initial;
    edited.MenuSourceCrc++;
    assert(reloadMenu(edited).Timeout == 3);
    edited = initial;
    edited.EntryCount = 2;
    assert(reloadMenu(edited).DefaultIndex == 0);
    edited = initial;
    edited.Entries[2].Confirm = "Confirm";
    assert(reloadMenu(edited).DefaultIndex == 0);

    lastOs = STAGE0_ID_LINUX;
    assert(UniXNUConfigSavePrefs(&config, "android", TRUE, 15, UniXNUThemePicker, 0, FALSE) == EFI_SUCCESS);
    assert(writes == 2 && MenuPrefsValid(slots[4]));
    config = reloadMenu(initial);
    assert(config.RememberLast && config.Timeout == 15 && config.DefaultIndex == 2);
    assert(config.Theme == UniXNUThemePicker && !config.Lang && !config.Invert);
    assert(reloadMenu(edited).DefaultIndex == 1);
    lastOs = STAGE0_ID_NONE;
    assert(reloadMenu(initial).DefaultIndex == 1);

    slots[4][17] ^= 1;
    assert(reloadMenu(initial).Timeout == 8);
    unreadable = 4;
    config = reloadMenu(initial);
    assert(config.Timeout == 8);
    assert(UniXNUConfigSavePrefs(&config, "macos", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_DEVICE_ERROR);
    assert(writes == 2 && config.Timeout == 8);
    unreadable = 0;
    tornWrite = TRUE;
    assert(UniXNUConfigSavePrefs(&config, "macos", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_DEVICE_ERROR);
    assert(config.Timeout == 8 && config.DefaultIndex == 2 && reloadMenu(initial).Timeout == 8);
    tornWrite = FALSE;
    missing = TRUE;
    assert(UniXNUConfigSavePrefs(&config, "macos", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_NOT_FOUND);
    missing = FALSE;
    nvramMedia.LastBlock--;
    assert(UniXNUConfigSavePrefs(&config, "macos", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_UNSUPPORTED);
    assert(writes == 3 && reloadMenu(initial).Timeout == 3);
    nvramMedia.LastBlock++;

    // Alternate across sequence wrap and confirm a built-in configuration has its own identity.
    boot_guard_put32(slots[3] + 8, UINT32_MAX);
    boot_guard_put32(slots[3] + BOOT_GUARD_RECORD_BODY, boot_guard_crc32(slots[3], BOOT_GUARD_RECORD_BODY));
    edited = initial;
    edited.Volume = NULL;
    edited.MenuSourceCrc = 0;
    config = reloadMenu(edited);
    assert(config.Timeout == 3);
    assert(UniXNUConfigSavePrefs(&config, "installer", FALSE, 10, UniXNUThemeMinimal, 1, FALSE) == EFI_SUCCESS);
    assert(reloadMenu(edited).DefaultIndex == 3 && reloadMenu(edited).Timeout == 10);
    assert(boot_guard_get32(slots[4] + 8) == 0 && writes == 4);

    espMedia.ReadOnly = FALSE;
    config = reloadMenu(initial);
    tomlStatus = EFI_DEVICE_ERROR;
    assert(UniXNUConfigSavePrefs(&config, "android", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_DEVICE_ERROR);
    assert(config.Timeout == 3 && tomlSaves == 1);
    tomlStatus = EFI_SUCCESS;
    assert(UniXNUConfigSavePrefs(&config, "android", FALSE, 5, UniXNUThemePicker, 0, FALSE) == EFI_SUCCESS);
    assert(config.Timeout == 5 && config.DefaultIndex == 1 && tomlSaves == 2 && writes == 4);
    return 0;
}
