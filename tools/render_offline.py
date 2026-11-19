"""Render saved kinematic FK output; no tracking or physics is implied."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    report=json.loads((a.directory/'report.json').read_text())
    for mode in ['single','rolling']:
        fig=plt.figure(figsize=(12.8,8),dpi=100,facecolor='#f3f5f8')
        panels=[]
        for k,name in enumerate(['forward','backward','left','right']):
            data=np.load(a.directory/(name+'_'+mode+'.npz'))
            joints=data['joints']; parents=data['parents'];command=data['command']
            ax=fig.add_subplot(2,2,k+1,projection='3d');ax.view_init(18,-55)
            ax.set_box_aspect((1,1,1.1));ax.set_zlim(0,2.5);ax.set_zticks(np.arange(0,2.6,.5))
            ax.set_xlabel('X forward (m)');ax.set_ylabel('Y left (m)')
            lines=[]
            for i,parent in enumerate(parents):
                if parent>=0:
                    color='#d95f02' if 'left' in str(data['names'][i]).lower() else '#1b78a8'
                    lines.append((i,parent,ax.plot([],[],[],lw=3,color=color)[0]))
            actual=ax.plot([],[],[],color='#202b37',lw=1.5)[0]
            target=ax.plot([],[],[],color='#1d9b61',ls='--',lw=2)[0]
            panels.append((ax,joints,lines,actual,target,command,name))
        fig.suptitle(report['robot'].upper()+' | BEST ROOT + POSE | '+mode.upper()+' | 25 FPS\nKinematic skeleton only — no tracker / physics; orange = left | green dashed = commanded path',fontsize=13)
        fig.subplots_adjust(top=.85,bottom=.06,left=.02,right=.98,hspace=.28,wspace=.05)
        path=a.directory/(mode+'.mp4')
        proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1280x800','-r','25','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
        length=max(len(x[1]) for x in panels)
        for frame in range(length):
            for ax,joints,lines,actual,target,command,name in panels:
                f=min(frame,len(joints)-1);j=joints[f];center=j[0]
                ax.set_xlim(center[0]-1.25,center[0]+1.25);ax.set_ylim(center[1]-1.25,center[1]+1.25)
                for i,parent,line in lines:
                    pts=j[[parent,i]];line.set_data(pts[:,0],pts[:,1]);line.set_3d_properties(pts[:,2])
                xy=joints[:f+1,0];actual.set_data(xy[:,0],xy[:,1]);actual.set_3d_properties(np.zeros(len(xy))+.015)
                expected=joints[0,0,:2]+np.arange(f+1)[:,None]/25*command
                target.set_data(expected[:,0],expected[:,1]);target.set_3d_properties(np.zeros(len(expected))+.02)
                v=(joints[f,0,:2]-joints[max(0,f-5),0,:2])*25/max(1,min(f,5))
                ax.set_title(f'{name}: cmd ({command[0]:+.2f}, {command[1]:+.2f}) | actual ({v[0]:+.2f}, {v[1]:+.2f}) m/s',fontsize=10)
            fig.canvas.draw();pixels=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();proc.stdin.write(pixels.tobytes())
            if frame in [length//2,length-1]:fig.savefig(a.directory/(mode+f'_frame{frame:03d}.png'),dpi=100)
        proc.stdin.close()
        if proc.wait():raise RuntimeError('ffmpeg failed')
        plt.close(fig)
        print(path,flush=True)

if __name__=='__main__': main()
