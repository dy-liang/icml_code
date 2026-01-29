Install the Mujoco. 

Install the [MetaWorld](https://meta-world.github.io/)

Tips: please check that your mujoco_py can use gpu render to improve FPS during training.

```
mujoco_py.cymj
<module 'cymj' from './mujoco_py/generated/cymj_2.1.2.14_38_linuxgpuextensionbuilder_38.so'>
```

We would like to thank DrQ-v2 authors for open-sourcing the [DrQv2](https://github.com/facebookresearch/drqv2) codebase. Our implementation builds on top of their repository.



```bash
python train_mw.py task=pick-out-of-hole agent=drqv2_myv3 seed=121
```
