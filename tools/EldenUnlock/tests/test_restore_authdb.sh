#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Exercise the emergency script with real plist tooling and private fixture domains.
set -euo pipefail
fixture=$(mktemp -d /tmp/elden-login-restore.XXXXXX)
trap 'rm -rf "$fixture"' EXIT
script="$(dirname "$0")/../restore_authdb.sh"
sed -e "s|^BACKUP_DIR=.*|BACKUP_DIR=\"$fixture\"|" \
    -e "s|^PLUGIN_DIR=.*|PLUGIN_DIR=\"$fixture\"|" \
    -e "s|/var/run/org.elden.unlock.login.lock|$fixture/login.lock|" \
    -e 's|^/usr/bin/notifyutil .*|:|' "$script" > "$fixture/restore.sh"

id() { echo 0; }
security() {
  case "$*" in
    'authorizationdb read system.login.console') cat "$fixture/current.plist" ;;
    'authorizationdb write system.login.console') cat > "$fixture/current.plist" ;;
    'authorizationdb write system.login.screensaver') cat > "$fixture/screensaver.plist" ;;
    *) exit 1 ;;
  esac
}
defaults() {
  local domain
  case "$2" in
    /Library/Preferences/com.apple.loginwindow) domain="$fixture/login" ;;
    com.apple.universalaccess) domain="$fixture/ua" ;;
    *) exit 1 ;;
  esac
  /usr/bin/defaults "$1" "$domain" "${@:3}"
}
restore() ( source "$fixture/restore.sh" --keep-plugin --no-restart )

console="$fixture/system.login.console.plist"
plutil -create xml1 "$console"
plutil -insert mechanisms -json '["builtin:prelogin","loginwindow:login","Other:postlogin"]' "$console"
plutil -create xml1 "$fixture/system.login.screensaver.plist"
/usr/bin/defaults write "$fixture/login" accessibilitySettings -dict VoiceOverOnOff -bool true
restore
restore
[ "$(plutil -extract accessibilitySettings.VoiceOverOnOff raw -o - "$fixture/login.plist")" = true ]
[ "$(plutil -extract accessibilitySettings.virtualKeyboardOnOff raw -o - "$fixture/login.plist")" = true ]
[ "$(plutil -extract accessibilitySettings.AssistiveControlType raw -o - "$fixture/login.plist")" = 2 ]
[ "$(plutil -extract virtualKeyboardEnabledByAccessibility raw -o - "$fixture/ua.plist")" = true ]

/usr/bin/defaults write "$fixture/login" accessibilitySettings -dict-add AssistiveControlType -int 1
restore
[ "$(plutil -extract accessibilitySettings.AssistiveControlType raw -o - "$fixture/login.plist")" = 1 ]
/usr/bin/defaults write "$fixture/login" accessibilitySettings -dict-add AssistiveControlType -int 0 virtualKeyboardOnOff -bool false
for provider in '["Other:login"]' '["EldenUnlockPlugin:pin","loginwindow:login"]'; do
  plutil -replace mechanisms -json "$provider" "$console"
  if restore 2>"$fixture/error"; then
    echo "Unexpected success restoring an unrecognized login mechanism" >&2
    exit 1
  fi
  grep -q 'Native login did not become active' "$fixture/error"
  [ "$(plutil -extract accessibilitySettings.virtualKeyboardOnOff raw -o - "$fixture/login.plist")" = false ]
done
echo "PASS: standalone login restoration, repeat runs, Switch Control and unknown providers"
