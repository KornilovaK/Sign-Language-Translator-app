"""Package legacy Lite weights for the Tasks API after verifying tensor layouts."""
from zipfile import ZipFile
from pathlib import Path
import flatbuffers
from ai_edge_litert import schema_py_generated as schema
from analysis.contact_audit import OUT
from preprocessing.slovo_data import ROOT


def unpack(data):
    return schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data,0))


def shapes(model):
    g=model.subgraphs[0]
    return [(tuple(g.tensors[i].shape),g.tensors[i].type) for i in [*g.inputs,*g.outputs]]


def build():
    dest=OUT/'expanded'
    dest.mkdir(exist_ok=True)
    assets=ROOT.parent/'android/hands/build/intermediates/assets/debug'
    with ZipFile(ROOT/'models/hand_landmarker.task') as src, ZipFile(dest/'lite.task','w') as out:
        for key,name in [('palm_detection','hand_detector'),('hand_landmark','hand_landmarks_detector')]:
            file=name+'.tflite'
            base=unpack(src.read(file))
            lite=unpack((assets/(key+'_lite.tflite')).read_bytes())
            assert shapes(base)==shapes(lite),(shapes(base),shapes(lite))
            md=next(x for x in base.metadata if x.name==b'TFLITE_METADATA')
            lite.buffers.append(base.buffers[md.buffer])
            md.buffer=len(lite.buffers)-1
            lite.metadata=[md]
            b=flatbuffers.Builder(0)
            b.Finish(lite.Pack(b),file_identifier=b'TFL3')
            out.writestr(file,b.Output())


if __name__=='__main__':
    build()
