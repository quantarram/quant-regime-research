import os
os.environ['EVAL_MODE']='world_formation'
import cpe_world_run   # patches the panel loader
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'cpe_climate_eval.py')).read())
