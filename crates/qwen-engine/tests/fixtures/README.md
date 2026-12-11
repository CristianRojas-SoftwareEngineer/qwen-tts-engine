# Archivos de prueba de formatos de la referencia

Tonos de 440 Hz de 0,5 s en cada formato admitido y un MP4 con pista de
vídeo para el rechazo. Se generaron con ffmpeg (solo como herramienta de
preparación de pruebas; el motor no usa ffmpeg):

```sh
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -c:a flac tone-440.flac
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -c:a libmp3lame -b:a 192k tone-440.mp3
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -c:a libvorbis -b:a 192k tone-440.ogg
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -c:a aac -b:a 192k tone-440.m4a
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -c:a alac tone-440-alac.m4a
ffmpeg -f lavfi -i "sine=frequency=440:duration=0.5" -f lavfi -i "color=black:size=64x64:rate=5:duration=0.5" -c:a aac -shortest video-audio.mp4
```
