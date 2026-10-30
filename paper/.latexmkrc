# latexmk -pdf main.tex  (run from paper/)
$pdf_mode = 1;
$bibtex_use = 2;          # run bibtex when refs.bib changes; clean .bbl with -c
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error -file-line-error %O %S';
@default_files = ('main.tex');
$clean_ext = 'bbl run.xml synctex.gz';
