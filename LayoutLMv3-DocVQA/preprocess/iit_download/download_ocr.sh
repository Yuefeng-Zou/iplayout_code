wget http://datasets.cvc.uab.es/UCSF_IDL/index.txt
wget -i index.txt
# extract folder f, can be repeated for g,h,j,k
cat f.*|  tar xvzf -
