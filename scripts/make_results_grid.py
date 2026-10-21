"""Create a four-car results card using real pre-start RGB portraits and measured results."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from race_video_hud import NAMES

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def finish_order(cars):
    return sorted(cars, key=lambda c: (c.get('finish') is None,
                                       c['finish'] if c.get('finish') is not None else float('inf')))


def render(recording, output):
    meta = json.loads((recording / 'film.json').read_text())
    cars = finish_order(meta['cars'])
    if len(cars) != 4:
        raise ValueError('The four-place results card requires exactly four racers')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new('RGB', (1280, 720), '#0d1420')
    draw = ImageDraw.Draw(canvas)
    font = lambda size, bold=False: ImageFont.truetype(BOLD if bold else FONT, size)
    draw.text((48, 26), 'FINAL RESULTS', font=font(40, True), fill='white')
    draw.text((1232, 44), 'TOWN04', font=font(20), fill='#9caec3', anchor='ra')
    first = next((c['finish'] for c in cars if c.get('finish') is not None), None)
    portraits = []
    for i, car in enumerate(cars):
        x, y = 48 + (i % 2)*608, 110 + (i // 2)*282
        gold = '#f6c85f' if i == 0 else '#55677c'
        draw.rounded_rectangle((x, y, x+576, y+252), radius=14, fill='#1a2636', outline=gold, width=3 if i == 0 else 1)
        portrait = output.parent / (output.stem + '_' + car['name'] + '.png')
        # Every hero camera faces its own stationary car during the countdown.
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', '1',
                        '-i', str(recording / (car['name']+'_raw.mp4')), '-frames:v', '1',
                        '-vf', 'crop=440:250:420:270,scale=344:196', '-threads', '1', str(portrait)], check=True)
        with Image.open(portrait) as photo:
            canvas.paste(photo.convert('RGB'), (x+14, y+38))
        label = ['1st', '2nd', '3rd', '4th'][i]
        draw.text((x+376, y+16), label, font=font(40, True), fill=gold if i == 0 else 'white')
        draw.text((x+376, y+69), 'WINNER' if i == 0 else 'FINISHER' if car.get('finish') is not None else 'DNF',
                  font=font(15, True), fill=gold if i == 0 else '#9caec3')
        model = NAMES.get(car['model'], car['model'].split('.')[-1].replace('_', ' ').upper())
        words, line, lines = model.split(), '', []
        for word in words:
            trial = (line+' '+word).strip()
            if draw.textlength(trial, font=font(19, True)) > 184 and line:
                lines.append(line); line = word
            else:
                line = trial
        lines.append(line)
        for row, text in enumerate(lines):
            draw.text((x+376, y+104+26*row), text, font=font(19, True), fill='white')
        time = car.get('finish')
        if time is not None:
            value = '%d:%06.3f' % (int(time)//60, time % 60) if i == 0 else '+%.3f s' % (time-first)
            draw.text((x+376, y+207), value, font=font(19), fill=gold if i == 0 else '#d2dde9')
        portraits.append(dict(car=car['name'], model=car['model'], position=label, image=str(portrait)))
    canvas.save(output)
    output.with_suffix('.json').write_text(json.dumps(dict(recording=str(recording),
        description='Classification by measured finish time; real pre-start vehicle portraits', cars=portraits), indent=2))
    print('Saved results grid', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.recording, args.output)
