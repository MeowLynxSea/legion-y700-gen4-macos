// SPDX-License-Identifier: BSD-2-Clause-Patent
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const assert = require('node:assert/strict')

const root = path.join(__dirname, '..')
const context = vm.createContext({ ObjC: { import() {} } })
function load(name, end) {
    const file = fs.readFileSync(path.join(root, name + '.js'), 'utf8')
    const marker = file.indexOf(end)
    assert.ok(marker > 0, name + '.js 缺少加载边界')
    vm.runInContext(file.slice(0, marker), context, { filename: name + '.js' })
}
load('Gestures', 'var scaleTimeout')
load('tablet', 'function gesturePrefs()')
const core = context.core

let passed = 0
function check(name, fn) {
    fn()
    passed += 1
    console.log('ok ' + passed + ' - ' + name)
}

check('nine gesture inputs', () => assert.equal(core.items.length, 9))
check('eleven actions and Chinese label round-trip', () => {
    assert.equal(core.actions.length, 11)
    for (const [id, label] of core.actions) {
        assert.equal(core.actionLabel(id), label)
        assert.equal(core.actionIdByLabel(label), id)
    }
})
check('three inner-display scales and default fallback', () => {
    assert.deepEqual(Array.from(core.scales, item => item.percent), [200, 225, 250])
    const fallback = core.defaults()
    assert.equal(fallback.gesture.items.up, 'desktop')
    assert.equal(fallback.gesture.items.hold, 'shelf')
    assert.equal(fallback.gesture.items.switcher, 'switcher')
    assert.equal(fallback.gesture.enabled, true)
})
check('empty and invalid JSON fall back safely', () => {
    assert.equal(core.parse('{').status, 'invalid')
    assert.equal(core.parse('').status, 'empty')
    assert.equal(core.parse('[]').status, 'invalid')
    assert.deepEqual(JSON.parse(JSON.stringify(core.parse('{').state)), JSON.parse(JSON.stringify(core.defaults())))
})
check('nine inputs x eleven actions serialize and parse compatibly', () => {
    const doc = core.defaults()
    doc.autoMaximize = false
    doc.libraryTouch = false
    for (const [item] of core.items) {
        for (const [action] of core.actions) {
            doc.gesture.items[item] = action
            const encoded = core.serialize(core.document(doc, { extension: true }))
            const read = context.parseGestureState(encoded)
            assert.equal(read.items[item], action)
            assert.equal(read.autoMaximize, false)
            assert.equal(read.libraryTouch, false)
            assert.equal(core.parse(encoded).document.extension, true)
        }
    }
})
check('unknown mappings fall back and null/false disable', () => {
    const parsed = core.parse(JSON.stringify({
        autoMaximize: false,
        libraryTouch: false,
        gesture: { enabled: false, items: { up: 'unknown', down: null, left: false, tap: 'pinyin' } }
    })).state
    assert.equal(parsed.autoMaximize, false)
    assert.equal(parsed.libraryTouch, false)
    assert.equal(parsed.gesture.enabled, false)
    assert.equal(parsed.gesture.items.up, 'desktop')
    assert.equal(parsed.gesture.items.down, 'none')
    assert.equal(parsed.gesture.items.left, 'none')
    assert.equal(parsed.gesture.items.tap, 'pinyin')
})
// Run the real window controller with a small, in-memory Accessibility model.
const tablet = fs.readFileSync(path.join(root, 'tablet.js'), 'utf8')
check('Dock restores the prior auto-hide preference when the gesture strip stops', () => {
    const source = tablet.slice(tablet.indexOf('var dock ='), tablet.indexOf('function tabletScreen()'))
    let hidden = false
    const timers = new Set()
    const env = {
        ObjC: { bindFunction() {}, unwrap: value => value },
        $: {
            NSScreen: { screens: { count: 1 } },
            CoreDockGetAutoHideEnabled: () => hidden,
            CoreDockSetAutoHideEnabled(value) { hidden = value }
        },
        workspace: { frontmostApplication: { activationPolicy: 0, bundleIdentifier: 'test.app' } },
        locked: () => false, sleeping: false, panel: {}, strip: {}, keyboardID: 'keyboard',
        timer(seconds, name) {
            timers.add(name)
            return { get invalidate() { timers.delete(name) } }
        }
    }
    vm.runInNewContext(source, env)
    const dock = env.dock
    dock.setActive(true)
    dock.sync()
    assert.equal(hidden, true)
    dock.front(env.workspace.frontmostApplication)
    dock.setActive(false)
    assert.equal(hidden, false)
    assert.equal(timers.size, 0)
    dock.sync()
    assert.equal(hidden, false)
    hidden = true
    dock.setActive(true)
    assert.equal(dock.reveal(), true)
    dock.sync()
    assert.equal(hidden, false)
    dock.setActive(false)
    assert.equal(hidden, true)
    assert.equal(timers.size, 0)
    hidden = false
    dock.setActive(true)
    dock.sync()
    assert.equal(hidden, true)
    dock.reveal()
    dock.sync()
    assert.equal(hidden, false)
    hidden = true // The user changes the preference while the Dock is visible.
    dock.setActive(false)
    assert.equal(hidden, true)
    assert.equal(timers.size, 0)
})
const start = tablet.indexOf('var windowTools=')
const end = tablet.indexOf('function gridMetrics(', start)
assert.ok(start >= 0 && end > start)
function corner(bundleIdentifier = 'example.app') {
    const button = { AXEnabled: true }
    const win = {
        AXSubrole: 'AXStandardWindow', AXMain: true, AXFullScreen: false,
        AXModal: false, AXCloseButton: button
    }
    const app = { processIdentifier: 1, bundleIdentifier, AXFocusedWindow: win }
    const notices = []
    const presses = []
    const api = Object.assign(value => value, {
        CFEqual: Object.is,
        AXUIElementPerformAction(target) {
            presses.push(target)
            return 0
        },
        AXUIElementIsAttributeSettable(target, key, writable) {
            writable[0] = true
            return 0
        },
        AXUIElementSetAttributeValue(target, key, value) {
            target[key] = value
            return 0
        }
    })
    const env = {
        $: api, ObjC: { unwrap: value => value?.valueOf() }, Ref: () => [],
        keyboardID: 'keyboard', workspace: { frontmostApplication: app },
        sleeping: false, locked: () => false, timer: () => ({}),
        axApp: () => app,
        // AX booleans are non-null objects even when they wrap false.
        axRead: (target, key) => typeof target[key] === 'boolean' ? Object(target[key]) : target[key],
        navigation: { notice: text => notices.push(text) }
    }
    vm.runInNewContext(tablet.slice(start, end), env)
    env.windowTools.capture()
    return { app, win, button, presses, notices, env, tools: env.windowTools }
}

check('corner close rechecks the original window after leaving full screen', () => {
    for (const switched of [false, true]) {
        const { win, app, button, presses, tools } = corner()
        win.AXFullScreen = true
        button.AXEnabled = false
        assert.equal(tools.perform('close'), true)
        assert.equal(win.AXFullScreen, false)
        assert.equal(presses.length, 0)
        button.AXEnabled = true
        if (switched) app.AXFocusedWindow = { ...win }
        tools.closeAfterFull()
        assert.deepEqual(presses, switched ? [] : [button])
    }
})

check('corner close aborts when focus changes during AXEnabled read', () => {
    for (const fullScreen of [false, true]) {
        for (const switchApp of [false, true]) {
            const { app, win, button, env, presses, tools } = corner()
            if (fullScreen) {
                win.AXFullScreen = true
                button.AXEnabled = false
                assert.equal(tools.perform('close'), true)
                button.AXEnabled = true
            }
            const read = env.axRead
            env.axRead = (target, key) => {
                if (key === 'AXEnabled') {
                    if (switchApp) env.workspace.frontmostApplication = { processIdentifier: 2 }
                    else app.AXFocusedWindow = { ...win }
                }
                return read(target, key)
            }
            if (fullScreen) tools.closeAfterFull()
            else assert.equal(tools.perform('close'), false)
            assert.equal(presses.length, 0)
        }
    }
})

check('corner actions preserve permission and timeout errors on the final focus check', () => {
    for (const [code, message] of [[-25211, '请检查辅助功能授权'], [-25204, '窗口暂时未响应']]) {
        const { env, tools, presses } = corner()
        const read = env.axRead
        let focusReads = 0
        env.axRead = (target, key, onError) => {
            if (key === 'AXFocusedWindow' && ++focusReads === 2) {
                onError(code)
                return null
            }
            return read(target, key)
        }
        assert.equal(tools.perform('close'), false)
        assert.equal(tools.failure(), message)
        assert.deepEqual(presses, [])
    }
})

check('corner full screen falls back to zoom only on the captured window', () => {
    for (const missing of [true, false]) {
        for (const switched of [true, false]) {
            const { app, win, env, tools, presses } = corner()
            const zoom = win.AXZoomButton = {}
            const read = env.axRead
            env.axRead = (target, key, onError) => {
                if (missing && key === 'AXFullScreen') {
                    onError(-25205)
                    return null
                }
                if (switched && key === 'AXZoomButton') app.AXFocusedWindow = { ...win }
                return read(target, key)
            }
            env.$.AXUIElementIsAttributeSettable = (target, key, writable) => {
                writable[0] = false
                return 0
            }
            assert.equal(tools.perform('full'), !switched)
            assert.deepEqual(presses, switched ? [] : [zoom])
            if (switched) assert.equal(tools.failure(), '窗口已切换，请重新选择')
        }
    }
})

check('corner full screen never retries a timed-out write with a zoom press', () => {
    const { win, env, tools, presses } = corner()
    win.AXZoomButton = {}
    env.$.AXUIElementSetAttributeValue = () => -25204
    assert.equal(tools.perform('full'), false)
    assert.equal(tools.failure(), '窗口暂时未响应')
    assert.deepEqual(presses, [])
})

check('QQ 7.0.6 login window minimizes without pressing close', () => {
    const { win, app, presses, notices, tools, env } = corner('com.tencent.qq')
    app.bundleURL = { path: 'QQ.app' }
    win.AXTitle = 'QQ'
    env.windowRect = () => ({ width: 320, height: 460 })
    env.$.NSBundle = {
        bundleWithPath: () => ({
            isNil: () => false,
            objectForInfoDictionaryKey: () => '7.0.6'
        })
    }
    assert.equal(tools.perform('close'), true)
    assert.equal(win.AXMinimized, true)
    assert.equal(presses.length, 0)
    assert.deepEqual(notices, ['QQ 已最小化'])
})

check('library reopen, pin, outside click, title drag and gesture toggle use one panel', () => {
    const timers = new Set()
    const actions = []
    const win = {
        contentView: { addSubview() {} },
        setFrameOrigin() {},
        makeKeyAndOrderFront() { this.isVisible = true; actions.push('front') },
        orderOut() { this.isVisible = false },
        performWindowDragWithEvent() { actions.push('drag') }
    }
    const view = { alloc: { initWithFrame: () => ({}) } }
    const api = Object.assign(value => value, {
        NSMakeRect: (x, y, width, height) => ({ origin: { x, y }, size: { width, height } }),
        NSMakePoint: (x, y) => ({ x, y }),
        NSNotificationCenter: { defaultCenter: { addObserverSelectorNameObject() {} } },
        NSNormalWindowLevel: 0, NSFloatingWindowLevel: 3, NSColor: {},
        NSWindowAnimationBehaviorNone: 2,
        NSFont: { systemFontOfSize() {} }, NSTextField: { labelWithString: () => ({ cell: {} }) },
        NSImageView: view, Y700LibraryTouch: view,
        NSRunLoop: { mainRunLoop: { addTimerForMode() {} } },
        NSButton: { buttonWithTitleTargetAction: () => ({ setAccessibilityLabel() {} }) },
        Y700LibraryPanel: { alloc: { initWithContentRectStyleMaskBackingDefer(frame) {
            win.frame = frame
            return win
        } } },
        NSRunningApplication: { runningApplicationsWithBundleIdentifier: () => ({ count: 1 }) },
        NSDistributedNotificationCenter: { defaultCenter: {
            postNotificationNameObjectUserInfoDeliverImmediately(name, object, info) { actions.push([name, info.toggle]) }
        } }
    })
    const env = {
        $: api, root: '', home: '/test', strip: {}, desktopRole: 'library', sleeping: false,
        ObjC: {
            registerSubclass({ name, methods }) { env[name] = methods },
            deepUnwrap: value => value, unwrap: value => value
        },
        timer(seconds, name) {
            timers.add(name)
            return { get invalidate() { timers.delete(name) } }
        },
        files: {
            contentsOfDirectoryAtPathError: dir => dir === '/Applications' ? ['Test.app'] : [],
            fileExistsAtPath: () => true, displayNameAtPath: () => 'Test'
        },
        appImage: path => path,
        stage: { isOpen: () => false }, pinyin: { dismiss() {} }, navigation: { closeShelf() {} }, pull: { close() {} },
        glassWindow() {}, method: fn => fn, symbol: name => name, locked: () => false,
        gesturePrefs: () => ({ libraryTouch: true }),
        tabletScreen: () => ({ visibleFrame: api.NSMakeRect(0, 0, 800, 600) })
    }
    vm.runInNewContext(tablet.slice(end, tablet.indexOf('function appImage(', end)), env)
    const library = env.library
    library.open()
    library.reopen({ userInfo: null })
    assert.deepEqual(actions, ['front', 'front'])
    assert.equal(win.animationBehavior, api.NSWindowAnimationBehaviorNone)
    assert.equal(win.level, 0)
    assert.deepEqual([...timers], ['closeLibrary:'])
    const title = { locationInWindow: { x: 380, y: 520 } }
    env.Y700LibraryTouch['mouseDown:'](title)
    env.Y700LibraryTouch['mouseUp:'](title)
    assert.equal(actions.at(-1), 'drag')
    assert.ok(library.visible())
    library.togglePin()
    library.dismiss()
    assert.equal(win.level, 3)
    assert.ok(library.visible())
    assert.equal(timers.size, 0)
    library.togglePin()
    assert.equal(win.level, 0)
    assert.equal(timers.size, 1)
    library.dismiss()
    assert.equal(library.visible(), false)
    assert.equal(timers.size, 0)
    library.reopen({ userInfo: { toggle: true } })
    env.Y700LibraryTouch['mouseDown:']({ locationInWindow: { x: 92, y: 430 }, timestamp: 0 })
    assert.ok(timers.has('gridHold:'))
    library.reopen({ userInfo: { toggle: true } })
    assert.equal(library.visible(), false)
    assert.equal(timers.size, 0)
    env.desktopRole = 'strip'
    library.open()
    assert.deepEqual(actions.at(-1), ['org.elden.desktop.reopen.library', true])
})
console.log('Verified ' + passed + ' gesture test groups; 9 inputs x 11 actions = 99 mapping round-trips')
