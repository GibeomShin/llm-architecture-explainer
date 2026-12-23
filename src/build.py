s=open('page.html').read()
for k,f in dict(MODEL='model.js',ENGINE='engine.js',WEIGHTS4='minis.js',RUN4='engine4.js',DESIGNS='designs.js',TOWER='tower.js',RECORDED='recorded.js',TEXT='text.js',MODELS='models.js',PICTURE='picture.js',UI='ui.js',DETAIL4='detail4.js').items(): s=s.replace('/*%s*/'%k,open(f).read())
import os;open('../index.html','w').write(s)
