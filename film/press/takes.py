"""Original frame numbers in the source cut. Frames are inclusive and one-based."""
CUT=[('A',55,207,306),('D',666,797,201),('G',1342,1431,432)]
N=sum(b-a+1 for _,a,b,_ in CUT)
def window(i):
    for name,a,b,x in CUT:
        if a<=i<=b:return name,x
    raise ValueError(i)
