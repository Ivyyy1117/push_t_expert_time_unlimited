import numpy as np
import forward_expert as fw

class ContactSelection:
    """Original four-contact forecast and local failed-contact suppression."""
    def __init__(self, angle, model):
        priors=dict(fw.CalibratedPlanner('wide' if abs(angle)>60.05 else 'standard',model).PRIORS)
        for k,(base,turn) in fw.EXTRA.items(): priors[k]=np.r_[priors[base][:2],turn]
        priors,self.faces=fw.augmented(priors,fw.FACE_BY_NAME)
        self.memory=fw.LocalMemory(priors,self.faces)
    def choose(self,r,stagnant):
        q=fw.pose(r.env)[3]; yaw=abs(np.rad2deg(q[2])); remaining=r.limit-len(r.actions)
        rotations=[fw.Proposal('rotation:'+k,0.,0.,'rotation') for k in
                   (('arc','continuous') if yaw>60 else ('continuous','arc'))]
        rotations=[p for p in rotations if remaining>=80 and yaw>4.5 and not self.memory.blocked(q,p)]
        if yaw>18 and rotations: return rotations[0]
        options=self.memory.options(q,r.obs['robot0_eef_pos'],remaining,r.env.target_xy,r.env.target_yaw)
        if rotations and (not options or (yaw>6 and stagnant>=2)): return rotations[0]
        return options[0] if options else None

