APP := build/FlowLLM.app
ICONSET := Resources/AppIcon.iconset

.PHONY: app test icon

app: icon
	swift build -c release --product FlowLLM
	rm -rf $(APP)
	mkdir -p $(APP)/Contents/MacOS $(APP)/Contents/Resources
	cp "$$(swift build -c release --show-bin-path)/FlowLLM" $(APP)/Contents/MacOS/FlowLLM
	iconutil -c icns $(ICONSET) -o $(APP)/Contents/Resources/AppIcon.icns
	cp Info.plist $(APP)/Contents/Info.plist
	codesign --force --deep --sign - $(APP)

test:
	swift test

icon:
	python3 scripts/render_icon.py
