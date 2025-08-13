.PHONY: app clean

app:
	python -m pip install -U pyinstaller
	pyinstaller Mac.spec
	@echo "Built dist/HB\ Packager.app"

clean:
	rm -rf build dist __pycache__ *.spec hb_packager/__pycache__

.PHONY: dmg
dmg:
	python scripts/make_dmg.py


