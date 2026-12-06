import sys, json
def dec(tag):
    R=[]
    for l in open(f'./fpga_runs/{tag}/b1.txt'):
        p=l.split()
        if p[0]!='S': continue
        v=int(p[2],16); R.append(dict(idx=int(p[1]),done=(v>>59)&1,ep=(v>>46)&0x1fff,hits=(v>>38)&0xff,cyc=v&0xffffffff,us=(v&0xffffffff)*0.02))
    return R
if __name__=='__main__':
    R=dec(sys.argv[1])
    for r in R: print(r)
    json.dump(R,open(f'{sys.argv[1]}_board.json','w'))
