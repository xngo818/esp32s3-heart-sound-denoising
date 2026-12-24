from engine import *
split,part,total=sys.argv[1:]
name=f'formal_{split}_{part}.csv'
assert not (OUT/name).exists()
lock=check_lock()
rows=evaluate(split,lock['choice']['alpha'],shard=int(part),parts=int(total))
assert len(rows)%63==0
save(name,rows)
print('saved',name,len(rows),flush=True)
