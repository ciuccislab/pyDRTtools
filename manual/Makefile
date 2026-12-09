# Build the user manual: make -C manual. Generated files stay in manual/build/.
LATEXMK ?= latexmk
PDF = build/pyDRTtools_manual.pdf
OUTPUT = pyDRTtools_User_Manual.pdf

.PHONY: all clean
all:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -file-line-error -recorder -outdir=build pyDRTtools_manual.tex
	cp $(PDF) $(OUTPUT)

clean:
	$(LATEXMK) -C -outdir=build pyDRTtools_manual.tex
