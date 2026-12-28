# plot Fig2(a,b,c,d) sub figures and the shared colorbar (Fig2_colorbar.pdf)
~/Local/Anaconda3/bin/python3 make_Fig2_subfigures.py 

# combine (a), (b) and the colorbar into Fig2.pdf for the paper (c and d are not included)
sh ./combine_Fig2_subfigures.sh
