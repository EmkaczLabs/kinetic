import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window
import QtQuick.Dialogs

ApplicationWindow {
    id: root
    width: 1280
    height: 820
    minimumWidth: 960
    minimumHeight: 640
    visible: true
    title: "Kinetic"
    color: theme.canvas

    QtObject {
        id: theme
        readonly property color canvas: "#101014"
        readonly property color sidebar: "#141419"
        readonly property color surface: "#1a1a21"
        readonly property color raised: "#22222b"
        readonly property color stroke: "#30303a"
        readonly property color text: "#f4f2f8"
        readonly property color muted: "#a5a2b1"
        readonly property color subtle: "#6e6b79"
        readonly property color violet: "#8B5CF6"
        readonly property color violetWash: "#2b2140"
        readonly property color cyan: "#66d9e8"
        readonly property color pink: "#f28ac8"
        readonly property color green: "#83d6a5"
        readonly property color amber: "#efbd76"
        readonly property color error: "#f28a8a"
    }
    property int page: 0
    property bool editingPlacement: false
    property bool mirroredPreview: true
    property bool showHands: true
    property bool showFace: true
    property bool showBody: true
    property bool showLandmarks: false
    property bool showConnections: true

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.preferredWidth: 190
            Layout.minimumWidth: 176
            Layout.fillHeight: true
            color: theme.sidebar
            border.color: theme.stroke
            border.width: 1

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    Layout.bottomMargin: 20
                    spacing: 10
                    Rectangle {
                        width: 34; height: 34; radius: 11
                        color: theme.violet
                        Text { anchors.centerIn: parent; text: "K"; color: "white"; font.pixelSize: 20; font.bold: true }
                    }
                    ColumnLayout {
                        spacing: 1
                        Text { text: "Kinetic"; color: theme.text; font.pixelSize: 17; font.weight: Font.DemiBold }
                        Text { text: "GESTURE CONTROL"; color: theme.subtle; font.pixelSize: 8; font.letterSpacing: 1.2 }
                    }
                }

                Repeater {
                    model: ["Overview", "Tracking Lab", "Performance", "Gestures", "Profiles", "Settings", "Reaction Studio"]
                    delegate: Button {
                        required property string modelData
                        required property int index
                        Layout.fillWidth: true
                        Layout.preferredHeight: 40
                        background: Rectangle {
                            radius: 9
                            color: root.page === index ? theme.violetWash : "transparent"
                            Rectangle { visible: root.page === index; width: 3; radius: 2; color: theme.violet; anchors.left: parent.left; anchors.verticalCenter: parent.verticalCenter; height: 20 }
                        }
                        contentItem: Text {
                            text: modelData
                            color: root.page === index ? theme.text : theme.muted
                            leftPadding: 8
                            verticalAlignment: Text.AlignVCenter
                            font.pixelSize: 13
                            font.weight: root.page === index ? Font.DemiBold : Font.Normal
                        }
                        onClicked: root.page = index
                    }
                }
                Item { Layout.fillHeight: true }
                Rectangle { Layout.fillWidth: true; height: 1; color: theme.stroke }
                RowLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 8
                    spacing: 8
                    Rectangle { width: 7; height: 7; radius: 4; color: backend.error.length > 0 ? theme.amber : theme.green }
                    Text { text: backend.error.length > 0 ? "Needs attention" : "LOCAL · LINUX"; color: theme.muted; font.pixelSize: 9 }
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            Rectangle {
                Layout.fillWidth: true
                height: 58
                color: theme.canvas
                border.color: theme.stroke
                border.width: 1
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 24
                    anchors.rightMargin: 24
                    Text { text: backend.profileName; color: theme.text; font.pixelSize: 13; font.weight: Font.DemiBold }
                    Item { Layout.fillWidth: true }
                    Rectangle {
                        radius: 12; color: theme.surface; border.color: theme.stroke; border.width: 1
                        implicitWidth: statusLabel.implicitWidth + 24; height: 30
                        RowLayout {
                            anchors.centerIn: parent; spacing: 7
                            Rectangle { width: 7; height: 7; radius: 4; color: backend.inputEnabled ? theme.amber : theme.green }
                            Text { id: statusLabel; text: backend.inputEnabled ? "Control on" : "Tracking safely"; color: theme.muted; font.pixelSize: 11 }
                        }
                    }
                }
            }

            StackLayout {
                id: pages
                currentIndex: root.page
                Layout.fillWidth: true
                Layout.fillHeight: true

                Flickable {
                    clip: true
                    contentHeight: overview.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: overview
                        width: parent.width - 48
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.top: parent.top
                        anchors.topMargin: 22
                        spacing: 16
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "Overview"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                            Item { Layout.fillWidth: true }
                            Switch {
                                id: controlSwitch
                                text: "Desktop control"
                                checked: backend.inputEnabled
                                onClicked: backend.setDesktopControl(checked)
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.preferredHeight: Math.max(330, Math.min(470, root.height * 0.53))
                            spacing: 14
                            PreviewPanel { Layout.fillWidth: true; Layout.fillHeight: true; expanded: false }
                            ColumnLayout {
                                Layout.preferredWidth: 220
                                Layout.fillHeight: true
                                spacing: 10
                                MetricTile { title: "CAPTURE"; value: backend.captureFps.toFixed(1) + " fps"; foot: "measured from frames"; Layout.fillWidth: true }
                                MetricTile { title: "HAND TRACKING"; value: backend.trackingFps.toFixed(1) + " fps"; foot: "inference results"; Layout.fillWidth: true }
                                MetricTile { title: "INFERENCE p95"; value: backend.latencyP95.toFixed(1) + " ms"; foot: "latest sample window"; Layout.fillWidth: true }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.fillHeight: true; radius: 12
                                    color: theme.surface; border.color: theme.stroke; border.width: 1
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 14; spacing: 9
                                        Text { text: "QUICK SETUP"; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 1 }
                                        Text { text: "Place your hand in view, choose a cursor preset, then enable desktop control when ready."; color: theme.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 12 }
                                        Item { Layout.fillHeight: true }
                                        Button { text: "Open Tracking Lab"; Layout.fillWidth: true; onClicked: root.page = 1 }
                                    }
                                }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            MetricTile { title: "ACTIVE PROFILE"; value: backend.profileName; foot: backend.cameraSummary; Layout.fillWidth: true }
                            MetricTile { title: "FRAME AGE"; value: backend.frameAgeMs.toFixed(1) + " ms"; foot: "capture to preview"; Layout.fillWidth: true }
                            MetricTile { title: "PROCESSING p95"; value: backend.processingP95.toFixed(1) + " ms"; foot: "worker loop"; Layout.fillWidth: true }
                        }
                    }
                }

                Flickable {
                    clip: true
                    contentHeight: trackingColumn.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: trackingColumn
                        width: parent.width - 48
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.top: parent.top
                        anchors.topMargin: 20
                        spacing: 14
                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                spacing: 2
                                Text { text: "Tracking Lab"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                                Text { text: "Live landmarks from the shared camera stream"; color: theme.muted; font.pixelSize: 12 }
                            }
                            Item { Layout.fillWidth: true }
                            CheckBox { text: "Mirror"; checked: root.mirroredPreview; onToggled: root.mirroredPreview = checked }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.preferredHeight: Math.max(380, Math.min(610, root.height * 0.68))
                            spacing: 14
                            PreviewPanel { Layout.fillWidth: true; Layout.fillHeight: true; expanded: true }
                            Rectangle {
                                Layout.preferredWidth: 230; Layout.fillHeight: true; radius: 12
                                color: theme.surface; border.color: theme.stroke; border.width: 1
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 14; spacing: 8
                                    Text { text: "OVERLAYS"; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 1 }
                                    CheckBox { text: "Hands & connections"; checked: root.showHands; onToggled: root.showHands = checked }
                                    CheckBox { text: "Facial contours"; checked: root.showFace; onToggled: root.showFace = checked }
                                    CheckBox { text: "Body skeleton"; checked: root.showBody; onToggled: root.showBody = checked }
                                    CheckBox { text: "Landmark points"; checked: root.showLandmarks; onToggled: root.showLandmarks = checked }
                                    CheckBox { text: "Connections"; checked: root.showConnections; onToggled: root.showConnections = checked }
                                    Rectangle { Layout.fillWidth: true; height: 1; color: theme.stroke; Layout.topMargin: 4; Layout.bottomMargin: 4 }
                                    Text { text: "DETECTED HANDS"; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 1 }
                                    Repeater {
                                        model: backend.handFrames
                                        delegate: RowLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            Text { text: modelData.id; color: theme.text; font.pixelSize: 12 }
                                            Item { Layout.fillWidth: true }
                                            Text { text: modelData.gesture.length > 0 ? modelData.gesture + "  " + Math.round(modelData.confidence * 100) + "%" : "Tracking"; color: theme.violet; font.pixelSize: 11 }
                                        }
                                    }
                                    Item { Layout.fillHeight: true }
                                    Text { text: "Frame age  " + backend.frameAgeMs.toFixed(1) + " ms"; color: theme.muted; font.pixelSize: 11 }
                                }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            MetricTile { title: "HAND POINTS"; value: backend.handPoints.length; foot: "both hands"; Layout.fillWidth: true }
                            MetricTile { title: "BODY POINTS"; value: backend.bodyPoints.length; foot: "pose landmarks"; Layout.fillWidth: true }
                            MetricTile { title: "FACE POINTS"; value: backend.facePoints.length; foot: "mesh landmarks"; Layout.fillWidth: true }
                        }
                    }
                }

                Flickable {
                    clip: true
                    contentHeight: performanceColumn.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: performanceColumn
                        width: parent.width - 48
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.top: parent.top
                        anchors.topMargin: 22
                        spacing: 14
                        Text { text: "Performance Lab"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                        Text { text: "Camera delivery, inference and responsiveness are reported separately."; color: theme.muted; font.pixelSize: 12 }
                        RowLayout { Layout.fillWidth: true; spacing: 10
                            MetricTile { title: "CAPTURE RATE"; value: backend.captureFps.toFixed(1) + " fps"; foot: "measured"; Layout.fillWidth: true }
                            MetricTile { title: "HAND RESULTS"; value: backend.trackingFps.toFixed(1) + " fps"; foot: "measured"; Layout.fillWidth: true }
                            MetricTile { title: "FRAME AGE"; value: backend.frameAgeMs.toFixed(1) + " ms"; foot: "capture to preview"; Layout.fillWidth: true }
                            MetricTile { title: "INFERENCE p95"; value: backend.latencyP95.toFixed(1) + " ms"; foot: "per sample window"; Layout.fillWidth: true }
                        }
                        RowLayout { Layout.fillWidth: true; spacing: 12
                            ChartPanel { title: "Capture and tracking rate"; firstValue: backend.captureFps; secondValue: backend.trackingFps; firstLabel: "Capture fps"; secondLabel: "Tracking fps"; firstColor: theme.violet; secondColor: theme.cyan; scale: 60; Layout.fillWidth: true; Layout.preferredHeight: 220 }
                            ChartPanel { title: "Latency percentiles"; firstValue: backend.latencyP95; secondValue: backend.processingP95; firstLabel: "Inference p95 ms"; secondLabel: "Processing p95 ms"; firstColor: theme.cyan; secondColor: theme.pink; scale: 50; Layout.fillWidth: true; Layout.preferredHeight: 220 }
                        }
                        Rectangle {
                            Layout.fillWidth: true; radius: 12; color: theme.surface; border.color: theme.stroke; border.width: 1; implicitHeight: 145
                            GridLayout {
                                anchors.fill: parent; anchors.margins: 16; columns: 3; rowSpacing: 12; columnSpacing: 24
                                Text { text: "Hand backend"; color: theme.muted }
                                ComboBox { model: ["cpu", "gpu"]; currentIndex: 0; onActivated: backend.setDelegate(currentText) }
                                Text { text: "CPU / GPU"; color: theme.muted }
                                Text { text: backend.cpuUtilization.toFixed(1) + "% / " + backend.gpuUtilization.toFixed(1) + "%"; color: theme.text }
                                Text { text: "Dropped frames"; color: theme.muted }
                                Text { text: backend.droppedFrames; color: theme.text }
                                Text { text: "Cursor updates"; color: theme.muted }
                                Text { text: backend.cursorUpdateFps.toFixed(1) + " fps"; color: theme.text }
                                Text { text: "Qt event-loop p95"; color: theme.muted }
                                Text { text: backend.eventLoopP95.toFixed(1) + " ms"; color: theme.text }
                                Text { text: "Qt event-loop p99"; color: theme.muted }
                                Text { text: backend.eventLoopP99.toFixed(1) + " ms"; color: theme.text }
                                Text { text: "Preview frame age p95"; color: theme.muted }
                                Text { text: backend.previewAgeP95.toFixed(1) + " ms"; color: theme.text }
                                Text { text: "RAM / GPU VRAM"; color: theme.muted }
                                Text { text: backend.ramMb.toFixed(0) + " / " + backend.gpuMemoryMb.toFixed(0) + " MiB"; color: theme.text }
                                Text { text: "Reaction queues · commands / events / assets"; color: theme.muted }
                                Text { text: backend.reactionQueueStats.commands + " / " + backend.reactionQueueStats.events + " / " + backend.reactionQueueStats.asset_loads; color: theme.text }
                                Text { text: "Virtual camera"; color: theme.muted }
                                Text { text: backend.virtualCameraOutputFps.toFixed(1) + " fps · " + backend.virtualCameraRepeatedFps.toFixed(1) + " repeats"; color: theme.text }
                            }
                        }
                    }
                }

                Flickable {
                    clip: true; contentHeight: gesturesColumn.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: gesturesColumn; width: parent.width - 48; anchors.horizontalCenter: parent.horizontalCenter; anchors.top: parent.top; anchors.topMargin: 22; spacing: 14
                        Text { text: "Gestures"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                        Text { text: "Recognized gestures and recent activation confidence."; color: theme.muted; font.pixelSize: 12 }
                        Rectangle {
                            Layout.fillWidth: true; radius: 12; color: theme.surface; border.color: theme.stroke; border.width: 1; implicitHeight: 128
                            ColumnLayout { anchors.fill: parent; anchors.margins: 16; spacing: 10
                                Text { text: "GESTURE TEST"; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 1 }
                                Text { text: backend.currentGesture.length > 0 ? backend.currentGesture : "Show a hand to begin"; color: theme.text; font.pixelSize: 20; font.weight: Font.DemiBold }
                                Text { text: "Confidence  " + Math.round(backend.gestureConfidence * 100) + "%"; color: theme.violet; font.pixelSize: 12 }
                            }
                        }
                        Text { text: "RECENT EVENTS"; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 1 }
                        Repeater {
                            model: backend.events
                            delegate: Rectangle {
                                required property string modelData
                                Layout.fillWidth: true; height: 42; radius: 9; color: theme.surface; border.color: theme.stroke; border.width: 1
                                Text { anchors.left: parent.left; anchors.leftMargin: 14; anchors.verticalCenter: parent.verticalCenter; text: modelData; color: theme.text; font.pixelSize: 12 }
                            }
                        }
                        Item { Layout.fillHeight: true }
                        Text { text: "Available: open palm · fist · pinch · peace · pointing · thumbs up/down · directional swipes"; color: theme.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 12 }
                    }
                }

                Flickable {
                    clip: true; contentHeight: profilesColumn.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: profilesColumn; width: parent.width - 48; anchors.horizontalCenter: parent.horizontalCenter; anchors.top: parent.top; anchors.topMargin: 22; spacing: 14
                        Text { text: "Profiles"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                        Text { text: "Choose a setup, then tune the tracking modules and cursor preset."; color: theme.muted; font.pixelSize: 12 }
                        Repeater {
                            model: backend.profileNames
                            delegate: Button {
                                required property string modelData
                                Layout.fillWidth: true; Layout.preferredHeight: 56
                                background: Rectangle { radius: 10; color: backend.profileName === modelData ? theme.violetWash : theme.surface; border.color: backend.profileName === modelData ? theme.violet : theme.stroke; border.width: 1 }
                                contentItem: RowLayout {
                                    Text { text: modelData; color: theme.text; font.pixelSize: 13; font.weight: Font.DemiBold }
                                    Item { Layout.fillWidth: true }
                                    Text { text: backend.profileName === modelData ? "ACTIVE" : "SELECT"; color: theme.violet; font.pixelSize: 9; font.letterSpacing: 1 }
                                }
                                onClicked: backend.selectProfile(modelData)
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; radius: 12; color: theme.surface; border.color: theme.stroke; border.width: 1; implicitHeight: 150
                            GridLayout { anchors.fill: parent; anchors.margins: 16; columns: 2
                                Text { text: "Body tracking"; color: theme.muted }
                                CheckBox { checked: backend.bodyEnabled; onClicked: backend.setTrackingModules(checked, backend.faceEnabled) }
                                Text { text: "Face tracking"; color: theme.muted }
                                CheckBox { checked: backend.faceEnabled; onClicked: backend.setTrackingModules(backend.bodyEnabled, checked) }
                                Text { text: "Cursor preset"; color: theme.muted }
                                ComboBox { model: ["precision", "balanced", "responsive", "raw"]; onActivated: backend.setCursorPreset(currentText) }
                            }
                        }
                    }
                }

                Flickable {
                    clip: true; contentHeight: settingsColumn.implicitHeight + 48
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                    ColumnLayout {
                        id: settingsColumn; width: parent.width - 48; anchors.horizontalCenter: parent.horizontalCenter; anchors.top: parent.top; anchors.topMargin: 22; spacing: 14
                        Text { text: "Settings"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                        Text { text: "Camera, inference and application preferences."; color: theme.muted; font.pixelSize: 12 }
                        Rectangle {
                            Layout.fillWidth: true; radius: 12; color: theme.surface; border.color: theme.stroke; border.width: 1; implicitHeight: 405
                            GridLayout { anchors.fill: parent; anchors.margins: 16; columns: 2; rowSpacing: 10; columnSpacing: 18
                                Text { text: "Advertised mode"; color: theme.muted }
                                ComboBox { id: cameraMode; model: backend.cameraModes; textRole: "label"; currentIndex: backend.cameraModeIndex; enabled: count > 0; Layout.fillWidth: true }
                                Text { text: "Pixel format"; color: theme.muted }
                                ComboBox { model: backend.cameraFormats; currentIndex: Math.max(0, backend.cameraFormats.indexOf(backend.pixelFormat)); onActivated: backend.setPixelFormat(currentText) }
                                Text { text: "Exposure"; color: theme.muted }
                                ComboBox { model: ["auto", "manual"]; enabled: backend.cameraControlSupported("auto_exposure"); onActivated: backend.setExposureMode(currentText) }
                                Text { text: "Gain"; color: theme.muted }
                                Slider { from: backend.cameraControlMinimum("gain"); to: backend.cameraControlMaximum("gain"); value: backend.cameraGain; enabled: backend.cameraControlSupported("gain"); onPressedChanged: if (!pressed) backend.setCameraControl("gain", value) }
                                Text { text: "Manual exposure"; color: theme.muted }
                                Slider { from: backend.cameraControlMinimum("exposure_time_absolute"); to: backend.cameraControlMaximum("exposure_time_absolute"); value: backend.cameraControlValue("exposure_time_absolute"); enabled: backend.cameraControlSupported("exposure_time_absolute"); onPressedChanged: if (!pressed) backend.setCameraControl("exposure_time_absolute", value) }
                                Text { text: "White balance"; color: theme.muted }
                                ComboBox { model: ["auto", "manual"]; enabled: backend.cameraControlSupported("white_balance_automatic"); onActivated: backend.setWhiteBalanceMode(currentText) }
                                Text { text: "White balance temperature"; color: theme.muted }
                                Slider { from: backend.cameraControlMinimum("white_balance_temperature"); to: backend.cameraControlMaximum("white_balance_temperature"); value: backend.cameraControlValue("white_balance_temperature"); enabled: backend.cameraControlSupported("white_balance_temperature"); onPressedChanged: if (!pressed) backend.setCameraControl("white_balance_temperature", value) }
                                Text { text: "Auto exposure priority"; color: theme.muted }
                                CheckBox { enabled: backend.cameraControlSupported("auto_exposure_priority"); onClicked: backend.setCameraControl("auto_exposure_priority", checked ? 1 : 0) }
                                Button { text: "Apply camera mode"; enabled: cameraMode.count > 0; onClicked: backend.configureCameraMode(cameraMode.currentIndex) }
                                Button { text: "Stable frame rate"; onClicked: backend.applyStableFrameRate() }
                            }
                        }
                        Text { text: "Negotiated: " + backend.cameraSummary; color: theme.violet; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 12 }
                        Text { text: "Supported controls are discovered from the active camera. Unavailable settings are disabled and explained."; color: theme.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 12 }
                    }
                }

                Item {
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 8
                        ColumnLayout {
                            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 12
                            RowLayout {
                                Text { text: "Reaction Studio"; color: theme.text; font.pixelSize: 23; font.weight: Font.DemiBold }
                                Item { Layout.fillWidth: true }
                                Text { text: backend.reactionEnabled ? (backend.enabledReactionRuleCount > 0 ? "ARMED · " + backend.enabledReactionRuleCount + " RULES ON" : "ARMED · NO RULES") : "CLEAN OUTPUT"; color: backend.reactionEnabled ? theme.violet : theme.green; font.pixelSize: 9; font.letterSpacing: 1 }
                            }
                            Text { text: "Enable a rule for live triggers, or use Test to verify its effect."; color: theme.muted; font.pixelSize: 12 }
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true; radius: 14; color: theme.surface; border.color: theme.stroke; border.width: 1; clip: true
                                Image { id: studioPreviewImage; anchors.fill: parent; anchors.margins: 1; fillMode: Image.PreserveAspectFit; mirror: root.mirroredPreview; cache: false; source: root.page === 6 && backend.frameVersion > 0 ? "image://kinetic/camera?frame=" + backend.frameVersion : "" }
                                Rectangle {
                                    id: placement
                                    property real imageLeft: (parent.width - studioPreviewImage.paintedWidth) / 2
                                    property real imageTop: (parent.height - studioPreviewImage.paintedHeight) / 2
                                    visible: root.editingPlacement
                                    width: 92 * Math.max(0.5, Math.min(2.0, backend.selectedEffect.scale))
                                    height: 50 * Math.max(0.5, Math.min(2.0, backend.selectedEffect.scale))
                                    x: imageLeft + backend.selectedEffect.x * studioPreviewImage.paintedWidth - width / 2
                                    y: imageTop + backend.selectedEffect.y * studioPreviewImage.paintedHeight - height / 2
                                    color: "#338B5CF6"
                                    border.color: theme.violet
                                    border.width: 2
                                    Text { anchors.centerIn: parent; text: backend.selectedEffect.anchor; color: "white"; font.pixelSize: 10; font.bold: true }
                                    MouseArea {
                                        anchors.fill: parent
                                        anchors.rightMargin: 12; anchors.bottomMargin: 12
                                        drag.target: placement
                                        onReleased: backend.setEffectPlacement(
                                            (placement.x + placement.width / 2 - placement.imageLeft) / studioPreviewImage.paintedWidth,
                                            (placement.y + placement.height / 2 - placement.imageTop) / studioPreviewImage.paintedHeight)
                                    }
                                    Rectangle {
                                        width: 14; height: 14; radius: 4; color: theme.violet; border.color: "white"; border.width: 1
                                        anchors.right: parent.right; anchors.bottom: parent.bottom
                                        MouseArea {
                                            anchors.fill: parent
                                            property real startWidth: 0
                                            onPressed: startWidth = placement.width
                                            onPositionChanged: if (pressed) {
                                                const nextScale = Math.max(0.5, Math.min(2.0, startWidth / 92 + mouse.x / 92))
                                                backend.setEffectOptions(nextScale, backend.selectedEffect.opacity, backend.selectedEffect.rotation, backend.selectedEffect.duration, backend.selectedEffect.x, backend.selectedEffect.y, backend.selectedEffect.anchor)
                                            }
                                        }
                                    }
                                }
                                Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.margins: 12; radius: 7; color: "#bb101014"; width: previewModeLabel.implicitWidth + 18; height: 26
                                    Text { id: previewModeLabel; anchors.centerIn: parent; text: backend.processedPreview ? "PROCESSED" : "RAW"; color: theme.text; font.pixelSize: 9; font.bold: true; font.letterSpacing: 1 }
                                }
                            }
                            RowLayout {
                                Button { text: "Raw preview"; onClicked: backend.setProcessedPreview(false) }
                                Button { text: "Processed preview"; onClicked: backend.setProcessedPreview(true) }
                                CheckBox { text: "Edit placement"; checked: root.editingPlacement; onClicked: root.editingPlacement = checked }
                                Item { Layout.fillWidth: true }
                                Text { text: "Composite " + backend.compositorFps.toFixed(0) + " fps"; color: theme.muted; font.pixelSize: 10 }
                                Text { text: "Compose " + backend.compositingMs.toFixed(1) + " ms"; color: theme.muted; font.pixelSize: 10 }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 54; radius: 9; color: theme.surface; border.color: theme.stroke
                                ColumnLayout { anchors.fill: parent; anchors.margins: 8; spacing: 3
                                    Text { text: "Reaction timeline"; color: theme.muted; font.pixelSize: 9; font.weight: Font.DemiBold }
                                    ListView {
                                        Layout.fillWidth: true; Layout.fillHeight: true; orientation: ListView.Horizontal; spacing: 10
                                        clip: true; model: backend.reactionTimeline
                                        delegate: Text {
                                            required property var modelData
                                            text: modelData.time + "  " + modelData.name + " · " + modelData.phase + " · " + Math.round(modelData.confidence * 100) + "%"
                                            color: modelData.phase === "end" ? theme.subtle : theme.violet; font.pixelSize: 9; verticalAlignment: Text.AlignVCenter
                                        }
                                        Text { anchors.centerIn: parent; visible: backend.reactionTimeline.length === 0; text: "Waiting for gesture and expression events"; color: theme.subtle; font.pixelSize: 9 }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; radius: 11; color: theme.surface; border.color: theme.stroke; border.width: 1; implicitHeight: 132
                                ColumnLayout { anchors.fill: parent; anchors.margins: 14; spacing: 8
                                    RowLayout { Layout.fillWidth: true
                                        Text { text: "Virtual camera"; color: theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                                        Item { Layout.fillWidth: true }
                                Text {
                                    text: backend.virtualCameraState
                                    color: backend.virtualCameraState === "RUNNING" ? theme.green : backend.virtualCameraState === "ERROR" ? theme.error : backend.virtualCameraState === "STARTING" ? theme.amber : theme.muted
                                    font.pixelSize: 9; font.weight: Font.DemiBold
                                }
                                    }
                                    RowLayout { Layout.fillWidth: true
                                        ComboBox { id: virtualDevice; Layout.fillWidth: true; model: backend.virtualCameraDevices; textRole: "path"; displayText: currentIndex >= 0 ? currentText : "No camera devices discovered" }
                                        StudioButton { objectName: "virtualCameraStartButton"; text: backend.virtualCameraState === "STARTING" ? "Starting…" : "Start 720p · 30"; accent: true; enabled: backend.virtualCameraDevices.length > 0 && backend.virtualCameraState !== "STARTING" && backend.virtualCameraState !== "RUNNING"; onClicked: backend.startVirtualCamera(virtualDevice.currentText) }
                                        StudioButton { text: "Stop"; onClicked: backend.stopVirtualCamera() }
                                    }
                                    Text { Layout.fillWidth: true; text: backend.reactionError || "Output cadence is independent of physical capture; stale frames are repeated."; color: backend.reactionError ? theme.error : theme.muted; font.pixelSize: 10; wrapMode: Text.Wrap }
                                }
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 250; Layout.minimumWidth: 220; Layout.fillHeight: true; radius: 14; color: theme.surface; border.color: theme.stroke; border.width: 1
                            Flickable {
                                anchors.fill: parent; anchors.margins: 1; clip: true
                                contentHeight: studioSidebar.implicitHeight + 30
                                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                                ColumnLayout { id: studioSidebar; width: parent.width - 30; anchors.horizontalCenter: parent.horizontalCenter; anchors.top: parent.top; anchors.topMargin: 14; spacing: 10
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Reactions"; color: theme.text; font.pixelSize: 14; font.weight: Font.DemiBold }
                                    Item { Layout.fillWidth: true }
                                }
                                StudioButton { text: "Emergency stop · clean output"; caution: true; Layout.fillWidth: true; onClicked: backend.emergencyStopReactions() }
                                Text {
                                    text: backend.reactionEnabled ? "Global reactions are ARMED." : "GLOBAL DISARMED · automatic rules will be rejected."
                                    color: backend.reactionEnabled ? theme.green : theme.amber
                                    font.pixelSize: 10; font.weight: Font.DemiBold; wrapMode: Text.Wrap; Layout.fillWidth: true
                                }
                                StudioButton {
                                    visible: !backend.reactionEnabled
                                    text: "Enable all reactions"; accent: true; Layout.fillWidth: true
                                    onClicked: backend.setReactionsEnabled(true)
                                }
                                Text { text: "Reaction pipeline"; color: theme.text; font.pixelSize: 11; font.weight: Font.DemiBold }
                                Text { text: backend.reactionPipelineSummary; color: theme.muted; font.pixelSize: 9; wrapMode: Text.Wrap; Layout.fillWidth: true }
                                Repeater {
                                    model: backend.reactionDiagnosticEvents
                                    delegate: Text {
                                        required property var modelData
                                        Layout.fillWidth: true
                                        text: modelData.time + "  " + modelData.label
                                        color: modelData.time === "skipped" ? theme.amber : theme.subtle
                                        font.pixelSize: 8; wrapMode: Text.Wrap; maximumLineCount: 2; elide: Text.ElideRight
                                    }
                                }
                                Text { text: "Preset rules · edit by enabling and testing each reaction"; color: theme.muted; font.pixelSize: 10; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                Text { text: "Laughter detection"; color: theme.text; font.pixelSize: 11; font.weight: Font.DemiBold }
                                ComboBox {
                                    Layout.fillWidth: true
                                    model: ["Camera Only", "Audio Only", "Camera + Audio"]
                                    currentIndex: backend.laughterMode === "camera_only" ? 0 : backend.laughterMode === "audio_only" ? 1 : 2
                                    onActivated: backend.setLaughterMode(["camera_only", "audio_only", "camera_and_audio"][currentIndex])
                                }
                                CheckBox {
                                    text: "Enable local microphone analysis"
                                    checked: backend.microphoneRequested
                                    enabled: backend.laughterMode !== "camera_only"
                                    onClicked: backend.setMicrophoneEnabled(checked)
                                }
                                Text { text: "Microphone processing uses shared PipeWire/PulseAudio access; no audio is saved."; color: theme.subtle; font.pixelSize: 9; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                Text { text: "Live expression calibration · scores are signals, not emotion labels"; color: theme.text; font.pixelSize: 10; font.weight: Font.DemiBold; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                Repeater {
                                    model: ["laughter", "smile", "mouth_open", "surprise", "raised_eyebrows", "left_wink", "right_wink", "eyes_closed", "frown", "cheek_puff", "head_nod", "head_shake"]
                                    delegate: RowLayout {
                                        required property string modelData
                                        Layout.fillWidth: true; spacing: 5
                                        Text { text: modelData.replace("_", " "); color: theme.subtle; font.pixelSize: 8; Layout.preferredWidth: 76; elide: Text.ElideRight }
                                        Rectangle { Layout.fillWidth: true; height: 5; radius: 3; color: theme.raised
                                            Rectangle { width: parent.width * Math.max(0, Math.min(1, backend.expressionScores[modelData] || 0)); height: parent.height; radius: 3; color: theme.cyan }
                                        }
                                        Text { text: Math.round((backend.expressionScores[modelData] || 0) * 100) + "%"; color: theme.muted; font.pixelSize: 8; Layout.preferredWidth: 28 }
                                    }
                                }
                                Rectangle { Layout.fillWidth: true; height: 1; color: theme.stroke }
                                Text { text: "Effect inspector"; color: theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                                ComboBox {
                                    Layout.fillWidth: true; model: backend.reactionRules; textRole: "name"; currentIndex: backend.selectedRuleIndex
                                    onActivated: backend.selectEffectRule(backend.reactionRules[currentIndex].id)
                                }
                                ComboBox {
                                    Layout.fillWidth: true; model: ["center", "eyes", "forehead", "nose", "hand", "body"]
                                    currentIndex: Math.max(0, model.indexOf(backend.selectedEffect.anchor))
                                    onActivated: backend.setEffectOptions(backend.selectedEffect.scale, backend.selectedEffect.opacity, backend.selectedEffect.rotation, backend.selectedEffect.duration, backend.selectedEffect.x, backend.selectedEffect.y, currentText)
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Scale"; color: theme.subtle; font.pixelSize: 9 }
                                    Slider { Layout.fillWidth: true; from: 0.2; to: 3.0; value: backend.selectedEffect.scale; onPressedChanged: if (!pressed) backend.setEffectOptions(value, backend.selectedEffect.opacity, backend.selectedEffect.rotation, backend.selectedEffect.duration, backend.selectedEffect.x, backend.selectedEffect.y, backend.selectedEffect.anchor) }
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Opacity"; color: theme.subtle; font.pixelSize: 9 }
                                    Slider { Layout.fillWidth: true; from: 0; to: 1; value: backend.selectedEffect.opacity; onPressedChanged: if (!pressed) backend.setEffectOptions(backend.selectedEffect.scale, value, backend.selectedEffect.rotation, backend.selectedEffect.duration, backend.selectedEffect.x, backend.selectedEffect.y, backend.selectedEffect.anchor) }
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Rotation"; color: theme.subtle; font.pixelSize: 9 }
                                    Slider { Layout.fillWidth: true; from: -180; to: 180; value: backend.selectedEffect.rotation; onPressedChanged: if (!pressed) backend.setEffectOptions(backend.selectedEffect.scale, backend.selectedEffect.opacity, value, backend.selectedEffect.duration, backend.selectedEffect.x, backend.selectedEffect.y, backend.selectedEffect.anchor) }
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Duration"; color: theme.subtle; font.pixelSize: 9 }
                                    Slider { Layout.fillWidth: true; from: 0.2; to: 10; value: backend.selectedEffect.duration; onPressedChanged: if (!pressed) backend.setEffectOptions(backend.selectedEffect.scale, backend.selectedEffect.opacity, backend.selectedEffect.rotation, value, backend.selectedEffect.x, backend.selectedEffect.y, backend.selectedEffect.anchor) }
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Layer"; color: theme.subtle; font.pixelSize: 9 }
                                    Slider { Layout.fillWidth: true; from: -10; to: 10; stepSize: 1; value: backend.selectedEffect.z_order; onPressedChanged: if (!pressed) backend.setEffectLayerOrder(Math.round(value)) }
                                    Text { text: Math.round(backend.selectedEffect.z_order); color: theme.muted; font.pixelSize: 9 }
                                }
                                Repeater {
                                    model: backend.reactionRules
                                    delegate: Rectangle {
                                        required property var modelData
                                        Layout.fillWidth: true; Layout.preferredHeight: 104; radius: 9; color: theme.raised; border.color: theme.stroke; border.width: 1
                                        ColumnLayout { anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 7; anchors.topMargin: 5; anchors.bottomMargin: 3; spacing: 0
                                            RowLayout { Layout.fillWidth: true; spacing: 4
                                                CheckBox { checked: modelData.enabled; onClicked: backend.setReactionRuleEnabled(modelData.id, checked) }
                                                ColumnLayout { Layout.fillWidth: true; spacing: 2
                                                    Text { text: modelData.name; color: theme.text; font.pixelSize: 11; font.weight: Font.DemiBold; elide: Text.ElideRight; Layout.fillWidth: true }
                                                    Text { text: modelData.trigger.split("_").join(" "); color: theme.subtle; font.pixelSize: 9 }
                                                }
                                                StudioButton { objectName: "reactionTest_" + modelData.id; text: "Test"; Layout.preferredWidth: 54; onClicked: backend.testReactionRule(modelData.id) }
                                            }
                                            Text {
                                                objectName: "reactionStatus_" + modelData.id
                                                Layout.fillWidth: true; Layout.preferredHeight: 24
                                                text: {
                                                    backend.reactionPipelineSummary
                                                    return backend.reactionRuleStatus(modelData.id)
                                                }
                                                color: text.startsWith("Rejected") || text.startsWith("DISARMED") || text.startsWith("Matched") ? theme.amber : theme.subtle
                                                font.pixelSize: 8; wrapMode: Text.Wrap; maximumLineCount: 2; elide: Text.ElideRight
                                            }
                                            RowLayout { Layout.fillWidth: true; spacing: 4
                                                Text { text: "Threshold"; color: theme.subtle; font.pixelSize: 9 }
                                                Slider { Layout.fillWidth: true; from: 0.4; to: 0.95; value: modelData.threshold; onPressedChanged: if (!pressed) backend.setReactionThreshold(modelData.id, value) }
                                                Text { text: Math.round(modelData.threshold * 100) + "%"; color: theme.muted; font.pixelSize: 9 }
                                            }
                                        }
                                    }
                                }
                                RowLayout { Layout.fillWidth: true
                                    Text { text: "Asset library"; color: theme.text; font.pixelSize: 13; font.weight: Font.DemiBold }
                                    Item { Layout.fillWidth: true }
                                    StudioButton { text: "Import folder"; accent: true; onClicked: assetFolderDialog.open() }
                                }
                                Text { text: backend.assetLibrary.length + " local assets · async import · 256 MiB RAM / 128 MiB VRAM decoded cache"; color: theme.subtle; font.pixelSize: 9; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                Repeater {
                                    model: backend.assetLibrary
                                    delegate: Rectangle {
                                        required property var modelData
                                        Layout.fillWidth: true; Layout.preferredHeight: 54; radius: 9; color: theme.raised; border.color: theme.stroke; border.width: 1
                                        RowLayout { anchors.fill: parent; anchors.margins: 6; spacing: 7
                                            Image { Layout.preferredWidth: 42; Layout.preferredHeight: 42; source: modelData.available ? "file://" + modelData.path : ""; fillMode: Image.PreserveAspectCrop; asynchronous: true; cache: true }
                                            ColumnLayout { Layout.fillWidth: true; spacing: 2
                                                Text { text: modelData.name; color: theme.text; font.pixelSize: 10; elide: Text.ElideRight; Layout.fillWidth: true }
                                                Text { text: modelData.available ? modelData.kind + " · " + modelData.category : "Missing file"; color: modelData.available ? theme.subtle : theme.amber; font.pixelSize: 8 }
                                            }
                                            StudioButton { text: modelData.favorite ? "★" : "☆"; onClicked: backend.setAssetFavorite(modelData.id, !modelData.favorite) }
                                            StudioButton { text: "×"; caution: true; onClicked: backend.deleteAsset(modelData.id) }
                                        }
                                    }
                                }
                                Item { Layout.fillHeight: true }
                                RowLayout { Layout.fillWidth: true
                                    Button { text: backend.reactionEnabled ? "Disable reactions" : "Enable reactions"; Layout.fillWidth: true; onClicked: backend.setReactionsEnabled(!backend.reactionEnabled) }
                                }
                                Text { text: backend.emergencyShortcutStatus + " · local assets · RAM budget 256 MiB"; color: theme.subtle; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 9 }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    component PreviewPanel: Rectangle {
        required property bool expanded
        property int pageIndex: expanded ? 1 : 0
        readonly property bool activePreview: root.page === pageIndex
        implicitWidth: 640
        implicitHeight: 360
        Layout.minimumWidth: 360
        radius: 12
        color: theme.surface
        border.color: theme.stroke
        border.width: 1
        clip: true
        Image {
            id: liveImage
            anchors.fill: parent
            anchors.margins: 1
            fillMode: Image.PreserveAspectFit
            mirror: root.mirroredPreview
            cache: false
            source: parent.activePreview && backend.frameVersion > 0 ? "image://kinetic/camera?frame=" + backend.frameVersion : ""
        }
        Canvas {
            id: overlay
            anchors.fill: liveImage
            visible: parent.activePreview
            onPaint: {
                const ctx = getContext("2d")
                ctx.clearRect(0, 0, width, height)
                const paintW = liveImage.paintedWidth
                const paintH = liveImage.paintedHeight
                const left = (width - paintW) / 2
                const top = (height - paintH) / 2
                function point(p) {
                    const x = root.mirroredPreview ? p.x : 1 - p.x
                    return [left + x * paintW, top + p.y * paintH]
                }
                function points(data, links, color, radius, drawLines) {
                    if (!data || data.length === 0) return
                    if (drawLines && links) {
                        ctx.strokeStyle = color
                        ctx.lineWidth = expanded ? 1.4 : 1.1
                        ctx.beginPath()
                        for (let i = 0; i < links.length; i++) {
                            const a = data[links[i][0]], b = data[links[i][1]]
                            if (!a || !b) continue
                            const pa = point(a), pb = point(b)
                            ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1])
                        }
                        ctx.stroke()
                    }
                    if (root.showLandmarks) {
                        ctx.fillStyle = color
                        for (let i = 0; i < data.length; i++) {
                            const p = point(data[i])
                            ctx.beginPath(); ctx.arc(p[0], p[1], radius, 0, Math.PI * 2); ctx.fill()
                        }
                    }
                }
                if (root.showHands) {
                    for (let i = 0; i < backend.handFrames.length; i++) {
                        const hand = backend.handFrames[i]
                        points(hand.points, backend.handConnections, theme.violet, 2.8, root.showConnections)
                        if (hand.points.length > 0) {
                            const wrist = point(hand.points[0])
                            ctx.font = "11px sans-serif"
                            const label = hand.id + " · " + hand.gesture + " " + Math.round(hand.confidence * 100) + "%"
                            const labelWidth = ctx.measureText(label).width + 12
                            ctx.fillStyle = "#cc101014"
                            ctx.fillRect(wrist[0] + 6, wrist[1] - 25, labelWidth, 20)
                            ctx.fillStyle = "#f4f1fa"
                            ctx.fillText(label, wrist[0] + 12, wrist[1] - 11)
                        }
                    }
                }
                if (root.showBody) points(backend.bodyPoints, backend.bodyConnections, theme.pink, 2.0, root.showConnections)
                if (root.showFace) points(backend.facePoints, backend.faceConnections, theme.cyan, 1.0, root.showConnections)
                function cursorMarker(position, color) {
                    if (!position) return
                    const converted = point({x: position.x / (backend.frameWidth / backend.frameHeight), y: position.y})
                    ctx.strokeStyle = color
                    ctx.lineWidth = 2
                    ctx.beginPath(); ctx.arc(converted[0], converted[1], 6, 0, Math.PI * 2); ctx.stroke()
                }
                cursorMarker(backend.rawCursor, theme.pink)
                cursorMarker(backend.filteredCursor, theme.green)
            }
            Connections { target: backend; function onOverlay_changed() { if (overlay.parent.activePreview) overlay.requestPaint() } }
            Connections { target: backend; function onFrame_version_changed() { if (overlay.parent.activePreview) overlay.requestPaint() } }
        }
        Rectangle {
            anchors.left: parent.left; anchors.top: parent.top; anchors.margins: 12
            radius: 7; color: "#bb101014"; border.color: "#553f3b4a"; border.width: 1
            width: 86; height: 24
            RowLayout { anchors.centerIn: parent; spacing: 6
                Rectangle { width: 6; height: 6; radius: 3; color: theme.green }
                Text { text: "LIVE"; color: theme.text; font.pixelSize: 9; font.bold: true; font.letterSpacing: 1 }
            }
        }
        Rectangle {
            anchors.right: parent.right; anchors.top: parent.top; anchors.margins: 12
            radius: 7; color: "#bb101014"; border.color: "#553f3b4a"; border.width: 1
            width: cameraLabel.implicitWidth + 16; height: 24
            Text { id: cameraLabel; anchors.centerIn: parent; text: backend.captureFps.toFixed(1) + " fps"; color: theme.muted; font.pixelSize: 9 }
        }
        Rectangle {
            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
            height: 38; color: "#bb101014"
            Text { anchors.left: parent.left; anchors.leftMargin: 12; anchors.verticalCenter: parent.verticalCenter; text: backend.currentGesture.length > 0 ? backend.currentGesture : "Waiting for gesture"; color: theme.text; font.pixelSize: 11 }
            Text { anchors.right: parent.right; anchors.rightMargin: 12; anchors.verticalCenter: parent.verticalCenter; text: backend.frameAgeMs.toFixed(0) + " ms frame age"; color: theme.muted; font.pixelSize: 10 }
        }
    }

    FolderDialog {
        id: assetFolderDialog
        title: "Import a folder of reaction assets"
        onAccepted: backend.importAssetsFromFolder(selectedFolder.toString())
    }

    component StudioButton: Button {
        id: studioButton
        property bool accent: false
        property bool caution: false
        background: Rectangle {
            radius: 7
            color: studioButton.caution ? (studioButton.down ? "#4a2632" : "#30202a") : studioButton.accent ? (studioButton.down ? "#7046c5" : theme.violetWash) : (studioButton.down ? "#34323d" : "#24232b")
            border.color: studioButton.caution ? "#7b4051" : studioButton.accent ? theme.violet : theme.stroke
            border.width: 1
        }
        contentItem: Text {
            text: studioButton.text
            color: studioButton.caution ? "#f0a2b3" : studioButton.accent ? "#eee6ff" : theme.text
            font.pixelSize: 10
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }
    }

    component MetricTile: Rectangle {
        required property string title
        required property var value
        required property string foot
        Layout.fillWidth: true
        implicitHeight: 87
        radius: 11
        color: theme.surface
        border.color: theme.stroke
        border.width: 1
        ColumnLayout {
            anchors.fill: parent; anchors.margins: 13; spacing: 3
            Text { text: parent.parent.title; color: theme.subtle; font.pixelSize: 9; font.letterSpacing: 0.7 }
            Text { text: parent.parent.value; color: theme.text; font.pixelSize: 21; font.weight: Font.DemiBold }
            Text { text: parent.parent.foot; color: theme.violet; font.pixelSize: 9; elide: Text.ElideRight; Layout.fillWidth: true }
        }
    }

    component ChartPanel: Rectangle {
        id: chartPanel
        required property string title
        required property real firstValue
        required property real secondValue
        required property string firstLabel
        required property string secondLabel
        required property color firstColor
        required property color secondColor
        required property real scale
        Layout.fillWidth: true
        radius: 12
        color: theme.surface
        border.color: theme.stroke
        border.width: 1
        ColumnLayout {
            anchors.fill: parent; anchors.margins: 14; spacing: 8
            Text { text: parent.parent.title; color: theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
            RowLayout { spacing: 12
                Text { text: chartPanel.firstLabel; color: chartPanel.firstColor; font.pixelSize: 9 }
                Text { text: chartPanel.secondLabel; color: chartPanel.secondColor; font.pixelSize: 9 }
            }
            Canvas {
                id: chart
                Layout.fillWidth: true; Layout.fillHeight: true
                property var firstHistory: []
                property var secondHistory: []
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)
                    ctx.strokeStyle = "#30303a"; ctx.lineWidth = 1
                    for (let i = 0; i < 4; i++) { ctx.beginPath(); ctx.moveTo(0, i * height / 3); ctx.lineTo(width, i * height / 3); ctx.stroke() }
                    function trace(values, color) {
                        if (values.length < 2) return
                        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath()
                        for (let i = 0; i < values.length; i++) {
                            const x = i * width / (values.length - 1)
                            const y = height - Math.max(0, Math.min(values[i] / scale, 1)) * height
                            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                        }
                        ctx.stroke()
                    }
                    trace(firstHistory, firstColor); trace(secondHistory, secondColor)
                }
                Timer {
                    interval: 1000; repeat: true; running: true
                    onTriggered: {
                        chart.firstHistory = chart.firstHistory.concat([firstValue]).slice(-60)
                        chart.secondHistory = chart.secondHistory.concat([secondValue]).slice(-60)
                        chart.requestPaint()
                    }
                }
            }
        }
    }
}
