import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window

ApplicationWindow {
    id: root
    width: 1180; height: 760; minimumWidth: 900; minimumHeight: 620
    visible: true; title: "Kinetic"; color: "#111116"
    property int page: 0
    property color violet: "#9b7bff"
    property color panel: "#1c1c24"
    property color muted: "#a4a2b1"

    RowLayout {
        anchors.fill: parent; spacing: 0
        Rectangle {
            Layout.preferredWidth: 218; Layout.fillHeight: true; color: "#17171e"
            ColumnLayout {
                anchors.fill: parent; anchors.margins: 18; spacing: 8
                RowLayout {
                    Layout.bottomMargin: 20
                    Rectangle { width: 34; height: 34; radius: 11; color: root.violet
                        Text { anchors.centerIn: parent; text: "K"; color: "white"; font.bold: true; font.pixelSize: 20 }
                    }
                    ColumnLayout { spacing: 0
                        Text { text: "Kinetic"; color: "white"; font.pixelSize: 19; font.bold: true }
                        Text { text: "GESTURE CONTROL"; color: root.muted; font.pixelSize: 9; font.letterSpacing: 1.4 }
                    }
                }
                Repeater {
                    model: ["Overview", "Tracking Lab", "Performance Lab", "Gestures", "Profiles", "Settings"]
                    delegate: Button {
                        required property string modelData
                        required property int index
                        Layout.fillWidth: true; Layout.preferredHeight: 42
                        background: Rectangle { radius: 10; color: root.page === index ? "#302742" : "transparent" }
                        contentItem: Text { text: modelData; color: root.page === index ? "white" : root.muted; leftPadding: 12; verticalAlignment: Text.AlignVCenter; font.pixelSize: 14 }
                        onClicked: root.page = index
                    }
                }
                Item { Layout.fillHeight: true }
                Rectangle { Layout.fillWidth: true; height: 1; color: "#33313a" }
                Text { text: "LOCAL PROCESSING · LINUX"; color: root.muted; font.pixelSize: 9; Layout.bottomMargin: 8 }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0
            Rectangle {
                Layout.fillWidth: true; height: 62; color: "#15151b"
                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 26; anchors.rightMargin: 26
                    Text { text: ["Overview", "Tracking Lab", "Performance Lab", "Gestures", "Profiles", "Settings"][root.page]; color: "white"; font.pixelSize: 20; font.bold: true }
                    Item { Layout.fillWidth: true }
                    Rectangle { radius: 10; color: "#24232b"; width: 144; height: 32
                        Text { anchors.centerIn: parent; text: backend.profileName; color: root.violet; font.bold: true }
                    }
                    Text { text: backend.error; color: "#ff7777"; elide: Text.ElideRight; width: 220 }
                }
            }
            StackLayout {
                currentIndex: root.page; Layout.fillWidth: true; Layout.fillHeight: true
                Flickable {
                    contentHeight: overviewColumn.implicitHeight; clip: true
                    ColumnLayout {
                        id: overviewColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout { spacing: 3
                                Text { text: "Your gesture workspace"; color: "white"; font.pixelSize: 25; font.bold: true }
                                Text { text: "Track locally, tune your input, and keep the camera stream responsive."; color: root.muted }
                            }
                            Item { Layout.fillWidth: true }
                            Switch { text: "Desktop control"; checked: backend.inputEnabled; onToggled: backend.setDesktopControl(checked) }
                        }
                        RowLayout {
                            Layout.fillWidth: true; Layout.preferredHeight: 390; spacing: 18
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true; radius: 16; color: root.panel; clip: true
                                Image { id: preview; anchors.fill: parent; anchors.margins: 10; fillMode: Image.PreserveAspectFit; cache: false; source: backend.frameVersion > 0 ? "image://kinetic/camera?v=" + backend.frameVersion : "" }
                                Canvas {
                                    id: overviewOverlay
                                    anchors.fill: preview
                                    onPaint: {
                                        let ctx = getContext("2d"); ctx.clearRect(0,0,width,height)
                                        let points = backend.handPoints
                                        if (!points || points.length === 0) return
                                        ctx.fillStyle = "#b59bff"
                                        for (let p of points) { ctx.beginPath(); ctx.arc(p.x*width,p.y*height,4,0,Math.PI*2); ctx.fill() }
                                    }
                                    Connections {
                                        target: backend
                                        function onMetrics_changed() { overviewOverlay.requestPaint() }
                                        function onProfile_changed() { bodyToggle.checked = backend.bodyEnabled; faceToggle.checked = backend.faceEnabled }
                                    }
                                }
                                Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.margins: 18; radius: 8; color: "#b0202028"; width: 110; height: 28
                                    Text { anchors.centerIn: parent; text: "LIVE PREVIEW"; color: "white"; font.pixelSize: 10; font.bold: true }
                                }
                            }
                            ColumnLayout {
                                Layout.preferredWidth: 245; Layout.fillHeight: true; spacing: 12
                                MetricCard { title: "Capture rate"; value: backend.captureFps.toFixed(1) + " FPS"; note: "camera stream" }
                                MetricCard { title: "Hand tracking"; value: backend.trackingFps.toFixed(1) + " FPS"; note: "latest frame only" }
                                MetricCard { title: "Inference p95"; value: backend.latencyP95.toFixed(1) + " ms"; note: "sampled locally" }
                                Rectangle { Layout.fillWidth: true; Layout.fillHeight: true; radius: 14; color: root.panel
                                    ColumnLayout { anchors.fill: parent; anchors.margins: 16
                                        Text { text: "Quick setup"; color: "white"; font.bold: true }
                                        Text { text: "1  Position your hand in view\n2  Choose a cursor preset\n3  Enable desktop control when ready"; color: root.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true; Layout.fillHeight: true; verticalAlignment: Text.AlignVCenter }
                                    }
                                }
                            }
                        }
                        Rectangle { Layout.fillWidth: true; radius: 12; color: "#211d2b"; height: 48
                            Text { anchors.left: parent.left; anchors.leftMargin: 16; anchors.verticalCenter: parent.verticalCenter; text: backend.inputEnabled ? "Desktop input is enabled" : "Desktop input is off — tracking is safe to explore"; color: backend.inputEnabled ? "#ffc86b" : root.violet }
                        }
                    }
                }
                Flickable {
                    contentHeight: labColumn.implicitHeight; clip: true
                    ColumnLayout { id: labColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        Text { text: "Inspect the shared camera stream"; color: "white"; font.pixelSize: 23; font.bold: true }
                        RowLayout { Layout.fillWidth: true; Layout.preferredHeight: 390
                            Rectangle { Layout.fillWidth: true; Layout.fillHeight: true; radius: 16; color: root.panel
                                Image { id: labPreview; anchors.fill: parent; anchors.margins: 12; fillMode: Image.PreserveAspectFit; cache: false; source: backend.frameVersion > 0 ? "image://kinetic/camera?v=" + backend.frameVersion : "" }
                                Canvas {
                                    id: labOverlay
                                    anchors.fill: labPreview
                                    onPaint: {
                                        let ctx = getContext("2d"); ctx.clearRect(0,0,width,height)
                                        function dots(points, color, radius, stride) {
                                            if (!points) return
                                            ctx.fillStyle = color
                                            for (let i=0; i<points.length; i+=stride) { let p=points[i]; ctx.beginPath(); ctx.arc(p.x*width,p.y*height,radius,0,Math.PI*2); ctx.fill() }
                                        }
                                        dots(backend.bodyPoints, "#ff73cf", 3, 5)
                                        dots(backend.facePoints, "#63d6ff", 2, 8)
                                        dots(backend.handPoints, "#b59bff", 4, 1)
                                    }
                                    Connections { target: backend; function onMetrics_changed() { labOverlay.requestPaint() } }
                                }
                            }
                            ColumnLayout { Layout.preferredWidth: 260; Layout.fillHeight: true; spacing: 14
                                Text { text: "Tracking modules"; color: "white"; font.bold: true }
                                CheckBox { id: bodyToggle; text: "Body pose"; checked: backend.bodyEnabled; onToggled: backend.setTrackingModules(checked, faceToggle.checked) }
                                CheckBox { id: faceToggle; text: "Face landmarks"; checked: backend.faceEnabled; onToggled: backend.setTrackingModules(bodyToggle.checked, checked) }
                                Text { text: "Landmarks update from the same camera session. Optional face and body models run on a bounded background worker."; color: root.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                Text { text: "Hand landmarks: " + backend.handPoints.length; color: root.violet }
                                Text { text: "Body landmarks: " + backend.bodyPoints.length; color: root.violet }
                                Text { text: "Face landmarks: " + backend.facePoints.length; color: root.violet }
                            }
                        }
                    }
                }
                Flickable {
                    contentHeight: perfColumn.implicitHeight; clip: true
                    ColumnLayout { id: perfColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        Text { text: "Performance Lab"; color: "white"; font.pixelSize: 23; font.bold: true }
                        RowLayout { Layout.fillWidth: true
                            MetricCard { title: "Capture"; value: backend.captureFps.toFixed(1) + " FPS"; note: "measured" }
                            MetricCard { title: "Tracking"; value: backend.trackingFps.toFixed(1) + " FPS"; note: "hand inference" }
                            MetricCard { title: "Inference p95"; value: backend.latencyP95.toFixed(2) + " ms"; note: "per sample window" }
                            MetricCard { title: "Processing p95"; value: backend.processingP95.toFixed(2) + " ms"; note: "worker loop" }
                        }
                        Rectangle { Layout.fillWidth: true; height: 240; radius: 16; color: root.panel
                            ColumnLayout { anchors.fill: parent; anchors.margins: 20
                                Text { text: "Live tracking rate and processing latency"; color: "white"; font.bold: true }
                                Canvas { id: perfGraph; Layout.fillWidth: true; Layout.fillHeight: true
                                    property var rateHistory: []
                                    property var latencyHistory: []
                                    onPaint: {
                                        let ctx = getContext("2d"); ctx.clearRect(0,0,width,height)
                                        ctx.strokeStyle = "#403c4b"; ctx.lineWidth = 1
                                        for (let y=0; y<4; y++) { ctx.beginPath(); ctx.moveTo(0,y*height/3); ctx.lineTo(width,y*height/3); ctx.stroke() }
                                        function trace(values, scale, color) {
                                            if (values.length < 2) return
                                            ctx.strokeStyle=color; ctx.lineWidth=2; ctx.beginPath()
                                            for (let i=0; i<values.length; i++) { let x=i*width/Math.max(values.length-1,1); let y=height-Math.min(values[i]/scale,1)*height; if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y) }
                                            ctx.stroke()
                                        }
                                        trace(rateHistory, 60, "#a989ff")
                                        trace(latencyHistory, 30, "#58d4e8")
                                    }
                                    Timer { interval: 1000; repeat: true; running: true
                                        onTriggered: {
                                            perfGraph.rateHistory = perfGraph.rateHistory.concat([backend.trackingFps]).slice(-60)
                                            perfGraph.latencyHistory = perfGraph.latencyHistory.concat([backend.processingP95]).slice(-60)
                                            perfGraph.requestPaint()
                                        }
                                    }
                                }
                                Text { text: "Violet: FPS (0–60) · Cyan: processing p95 (0–30 ms)"; color: root.muted; font.pixelSize: 11 }
                            }
                        }
                        RowLayout { Layout.fillWidth: true
                            Text { text: "Cursor smoothing"; color: "white" }
                            ComboBox { model: ["one-euro", "raw", "ema", "kalman"]; onActivated: backend.setSmoothing(currentText) }
                        }
                    }
                }
                Flickable {
                    contentHeight: gestureColumn.implicitHeight; clip: true
                    ColumnLayout { id: gestureColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        Text { text: "Gesture activity"; color: "white"; font.pixelSize: 23; font.bold: true }
                        Text { text: "Recognized gesture triggers from the current session."; color: root.muted }
                        Repeater { model: backend.events
                            delegate: Rectangle { required property string modelData; Layout.fillWidth: true; height: 48; radius: 10; color: root.panel
                                Text { anchors.verticalCenter: parent.verticalCenter; anchors.left: parent.left; anchors.leftMargin: 16; text: modelData; color: root.violet }
                            }
                        }
                    }
                }
                Flickable {
                    contentHeight: profileColumn.implicitHeight; clip: true
                    ColumnLayout { id: profileColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        Text { text: "Choose a profile"; color: "white"; font.pixelSize: 23; font.bold: true }
                        Text { text: "Profiles are saved under ~/.config/kinetic. Desktop control starts disabled."; color: root.muted }
                        Repeater { model: backend.profileNames
                            delegate: Button { required property string modelData; Layout.fillWidth: true; Layout.preferredHeight: 60
                                background: Rectangle { radius: 12; color: backend.profileName === modelData ? "#302742" : root.panel }
                                contentItem: Text { text: modelData; color: "white"; leftPadding: 16; verticalAlignment: Text.AlignVCenter; font.pixelSize: 15 }
                                onClicked: backend.selectProfile(modelData)
                            }
                        }
                    }
                }
                Flickable {
                    contentHeight: settingsColumn.implicitHeight; clip: true
                    ColumnLayout { id: settingsColumn; width: parent.width; spacing: 18; anchors.margins: 24
                        Text { text: "Camera and tracking settings"; color: "white"; font.pixelSize: 23; font.bold: true }
                        Rectangle { Layout.fillWidth: true; height: 240; radius: 16; color: root.panel
                            GridLayout { anchors.fill: parent; anchors.margins: 20; columns: 2
                                Text { text: "Hand inference"; color: root.muted }
                                ComboBox { model: ["cpu", "gpu"]; currentIndex: 0; onActivated: backend.setDelegate(currentText) }
                                Text { text: "Camera"; color: root.muted }
                                TextField { id: cameraField; text: "auto"; placeholderText: "/dev/video0 or auto" }
                                Text { text: "Width"; color: root.muted }
                                SpinBox { id: widthField; from: 320; to: 1920; value: 1280; stepSize: 160 }
                                Text { text: "Height"; color: root.muted }
                                SpinBox { id: heightField; from: 240; to: 1080; value: 720; stepSize: 120 }
                                Text { text: "Requested FPS"; color: root.muted }
                                SpinBox { id: fpsField; from: 5; to: 60; value: 30; stepSize: 5 }
                                Button { text: "Apply camera settings"; onClicked: backend.configureCamera(cameraField.text, widthField.value, heightField.value, fpsField.value) }
                            }
                        }
                        Text { text: "Camera changes restart the tracking worker. Actual negotiated settings are reported by the runtime."; color: root.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                        Text { text: "Negotiated camera: " + backend.cameraSummary; color: root.violet; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                    }
                }
            }
        }
    }

    component MetricCard: Rectangle {
        required property string title; required property string value; required property string note
        Layout.fillWidth: true; Layout.preferredWidth: 150; Layout.preferredHeight: 106; radius: 14; color: root.panel
        ColumnLayout { anchors.fill: parent; anchors.margins: 15; spacing: 5
            Text { text: parent.parent.title; color: root.muted; font.pixelSize: 12 }
            Text { text: parent.parent.value; color: "white"; font.pixelSize: 23; font.bold: true }
            Text { text: parent.parent.note; color: root.violet; font.pixelSize: 10 }
        }
    }
}
