SPHINXBUILD ?= sphinx-build
SOURCEDIR = .
BUILDDIR = build

.PHONY: html clean
html:
	$(SPHINXBUILD) -W --keep-going -b html -d $(BUILDDIR)/doctrees $(SOURCEDIR) $(BUILDDIR)/html
clean:
	rm -rf $(BUILDDIR)
