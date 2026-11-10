# 298-84 SoftGym rollouts

Frozen checkpoint. No weight update.
- Weights unchanged: True

- fold_napkin_triangle correct: success=True IoU=0.845 landmark=0.021 m
- fold_napkin_triangle wrong: success=False IoU=0.585 landmark=0.228 m
- fold_napkin_triangle absent: success=False IoU=0.564 landmark=0.175 m
- fold_towel_half correct: success=True IoU=0.901 landmark=0.030 m
- fold_towel_half wrong: success=False IoU=0.543 landmark=0.214 m
- fold_towel_half absent: success=False IoU=0.506 landmark=0.215 m

- held-out fold_napkin_triangle seed 205: L1=0.0064
- held-out fold_towel_half seed 205: L1=0.0078
