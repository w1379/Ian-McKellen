"""Assemble or check the portable edit. Run in Blender 5.2 with --factory-startup."""
import bpy,sys,os,argparse
from pathlib import Path
F=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(F/'src'))
from editlist import CUT, TITLE, FPS, LAST, RATE, W, H
SOUND=[('Tail','Tail',8),('Steel','Iron',8),('Pressure','Pressure',8),
       ('Runoff','Gutters',5),('Street','Waverley',5),('Cloak','Cloth',4),
       ('Boots','Steps',4),('Breath','Breath',6),('Charles','Charles',2),('Erik','Erik',1)]
def scene():
    bpy.ops.wm.read_factory_settings(app_template='Video_Editing')
    s=bpy.context.scene;r=s.render
    s.name=TITLE
    s.frame_start=1;s.frame_end=LAST;s.frame_step=1;s.use_preview_range=False
    s.sync_mode='AUDIO_SYNC'
    s.view_settings.view_transform='Standard'
    s.view_settings.look='None'
    s.view_settings.exposure=0.
    s.view_settings.gamma=1.
    s.display_settings.display_device='sRGB'
    s.sequencer_colorspace_settings.name='sRGB'
    r.fps=FPS;r.fps_base=1.
    r.resolution_x,r.resolution_y,r.resolution_percentage=W,H,100
    r.pixel_aspect_x=r.pixel_aspect_y=1.
    r.use_sequencer=True;r.use_compositing=False;r.use_border=False;r.use_file_extension=True
    r.image_settings.media_type='VIDEO';r.image_settings.file_format='FFMPEG'
    r.ffmpeg.format='MPEG4';r.ffmpeg.codec='H264';r.ffmpeg.constant_rate_factor='PERC_LOSSLESS'
    r.ffmpeg.audio_codec='AAC';r.ffmpeg.audio_bitrate=320;r.ffmpeg.audio_mixrate=RATE
    r.ffmpeg.audio_channels='STEREO';r.ffmpeg.gopsize=30
    r.filepath='//Renders/New_cut_'
    s.audio_volume=1.
    s.use_audio_scrub=True
    ed=s.sequence_editor_create()
    ed.use_prefetch=True
    return s,ed

def workspace(s,ed):
    memo=bpy.data.texts.new('Reel notes')
    memo.write(f"""THE IRON RING
EDINBURGH    /    50 s

30 fps    •    Rec.709
{W} × {H}
48 kHz    •    24 bit

12   Waverley
11   Passage
10   Erik
09   Charles
08   Breath
07   Steps
06   Cloth
05   City
04   Rain
03   Pressure
02   Iron
01   Resonance

The ten stereo stems
sum at unity. Keep the
master WAV separate.

Picture and Sound live
beside this file.
Camera originals are
in the other .blends.

Home    Fit sequence
Space   Play
Ctrl F12   Output""")
    memo.use_fake_user=True
    for area in bpy.context.screen.areas:
        if area.type=='FILE_BROWSER':
            area.type='TEXT_EDITOR'
            a=area.spaces.active
            a.text=memo;a.show_line_numbers=False;a.show_syntax_highlight=False
            a.show_region_ui=False;a.show_word_wrap=False;a.font_size=13
            a.top=0
        elif area.type=='SEQUENCE_EDITOR':
            a=area.spaces.active
            a.show_region_ui=False
            a.show_region_toolbar=False
            a.show_seconds=True;a.show_markers=True
            if a.view_type=='SEQUENCER':
                a.show_region_channels=True
                a.show_overlays=True
                region=next(r for r in area.regions if r.type=='WINDOW')
                with bpy.context.temp_override(area=area,region=region):
                    if bpy.ops.sequencer.view_all.poll():bpy.ops.sequencer.view_all()
            elif a.view_type=='PREVIEW':
                a.show_overlays=False;a.show_gizmo=False
                a.use_zoom_to_fit=True
                region=next(r for r in area.regions if r.type=='PREVIEW')
                with bpy.context.temp_override(area=area,region=region):
                    if bpy.ops.sequencer.view_all_preview.poll():bpy.ops.sequencer.view_all_preview()

def create(root):
    s,ed=scene()
    for i,(src,lab,color) in enumerate(SOUND,1):
        path=root/'Sound'/(src+'.wav')
        if not path.is_file():raise FileNotFoundError(path)
        strip=ed.strips.new_sound(lab,str(path),i,1)
        strip.show_waveform=True
        strip.volume=1.;strip.pan=0.
        strip.color_tag='COLOR_%02d'%color
        strip.sound.use_memory_cache=True
        ed.channels[i].name=lab
        if strip.duration!=LAST:raise ValueError((path,strip.duration))
    ed.channels[11].name='Passage'
    ed.channels[12].name='Portrait'
    for code,title,i,j,lens,unit in CUT:
        path=root/'Picture'/(code+'.mov')
        if not path.is_file():raise FileNotFoundError(path)
        label=code+'    /    '+title
        strip=ed.strips.new_movie(label,str(path),11 if unit=='Passage' else 12,i)
        assert strip.duration==j-i+1 and strip.fps==30.,(path,strip.duration,strip.fps)
        strip.blend_type='REPLACE'
        strip.use_float=True
        strip.color_tag={'Passage':'COLOR_05','Black':'COLOR_09','Waverley':'COLOR_03'}[unit]
        strip.colorspace_settings.name='sRGB'
        s.timeline_markers.new(code,frame=i)
    for item in ed.strips:item.select=False
    ed.active_strip=ed.strips[0]
    s.frame_set(1)
    workspace(s,ed)
    bpy.context.preferences.filepaths.save_version=0
    # Set relative paths explicitly. Save As must not rebase them a second time.
    for x in ed.strips:
        if x.type=='SOUND':x.sound.filepath='//Sound/'+Path(x.sound.filepath).name
        else:x.filepath='//Picture/'+Path(x.filepath).name
    bpy.ops.wm.save_as_mainfile(filepath=str(root/'Cut.blend'),relative_remap=False,check_existing=False,compress=True)

def check(s,dest,frames,audio):
    dest.mkdir(exist_ok=True,parents=True)
    ed=s.sequence_editor
    assert (s.render.resolution_x,s.render.resolution_y)==(W,H)
    assert int(s.render.fps/s.render.fps_base)==FPS and s.frame_start==1 and s.frame_end==LAST
    assert len(ed.strips)==len(CUT)+len(SOUND)
    for strip in ed.strips:
        assert not strip.mute and not ed.channels[strip.channel].mute
        if strip.type=='SOUND':
            assert strip.volume==1 and strip.pan==0 and strip.right_handle==1501
            label=strip.sound.filepath
        else:label=strip.filepath
        assert label.startswith('//') and Path(bpy.path.abspath(label)).is_file(),label
        print('MEDIA',strip.channel,strip.left_handle,strip.right_handle,label,flush=True)
    for i in range(1,LAST+1):
        assert sum(x.type=='MOVIE' and x.left_handle<=i<x.right_handle for x in ed.strips)==1
    if audio:
        s.frame_set(1)
        out=dest/'Mix.wav'
        bpy.ops.sound.mixdown(filepath=str(out),check_existing=False,accuracy=256,
             container='WAV',codec='PCM',format='F32',mixrate=RATE,channels='STEREO')
        print('AUDIO',out,out.stat().st_size,flush=True)
    if frames:
        r=s.render
        r.image_settings.media_type='IMAGE'
        r.image_settings.file_format='PNG'
        r.image_settings.color_mode='RGB'
        r.image_settings.color_depth='16'
        r.image_settings.compression=1
        for i in frames:
            s.frame_set(i)
            r.filepath=str(dest/f'f{i:04d}.png')
            bpy.ops.render.render(write_still=True)
    print('CUT OK',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=F/'masters'/'Project')
    p.add_argument('--check',type=Path)
    p.add_argument('--frames',type=int,nargs='+')
    p.add_argument('--mix',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if a.check:check(bpy.context.scene,a.check.resolve(),a.frames,a.mix)
    else:create(a.root.resolve())
