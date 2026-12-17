"""Scene linear Rec.709 -> AgX using the same OCIO data as the Blender cameras."""
from pathlib import Path
from functools import lru_cache
import os,shutil
import numpy as np
import PyOpenColorIO as ocio
import OpenEXR
def readexr(p,key='RGB'):
    with OpenEXR.File(str(p)) as f:
        channels=f.channels()
        return np.array(channels[key].pixels if key in channels else channels['RGBA'].pixels,dtype=np.float32)
def writeexr(p,rgb,zip=True):
    k='RGB'if rgb.shape[-1]==3 else 'RGBA'
    header={'type':OpenEXR.scanlineimage,'compression':OpenEXR.ZIP_COMPRESSION if zip else OpenEXR.PIZ_COMPRESSION}
    with OpenEXR.File(header,{k:np.ascontiguousarray(rgb,dtype=np.float16)}) as f:f.write(str(p))
@lru_cache()
def config():
    path=os.environ.get('IRON_OCIO')
    if not path:
        tool=shutil.which(os.environ.get('BLENDER_BIN')or'blender')
        if not tool:raise FileNotFoundError('Set BLENDER_BIN to the Blender executable or IRON_OCIO to config.ocio.')
        folder=Path(tool).resolve().parent
        choices=sorted(folder.glob('*/datafiles/colormanagement/config.ocio'))
        if not choices:raise FileNotFoundError('Set IRON_OCIO to the Blender colormanagement/config.ocio file.')
        path=str(choices[-1])
    return ocio.Config.CreateFromFile(str(path))
@lru_cache(12)
def processor(view='AgX',look='AgX - Medium High Contrast',display='sRGB'):
    cfg=config()
    group=ocio.GroupTransform()
    if look:
        group.appendTransform(ocio.LookTransform(src='scene_linear',dst='scene_linear',looks=look))
    group.appendTransform(ocio.DisplayViewTransform(src='scene_linear',display=display,view=view))
    return cfg.getProcessor(group).getDefaultCPUProcessor()
def transform(image,exposure=-.12,**kw):
    sz=image.shape
    x=np.ascontiguousarray(image[...,:3],np.float32)*np.float32(2**exposure)
    processor(**kw).applyRGB(x)
    return x
def bytes_(rgb):
    return (np.clip(rgb,0,1)*255+.5).astype('uint8')
