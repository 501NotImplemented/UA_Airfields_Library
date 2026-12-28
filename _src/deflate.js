// bun deflate.js ТЕКА файл... : raw deflate рівня 12 (libdeflate) у ТЕКА/<номер>.z; номери - перед двокрапкою: 17:шлях
const fs = require('fs'), zlib = require('zlib');
const [out, ...files] = fs.readFileSync(0, 'utf8').split('\n').filter(Boolean);
for (const l of files) {
    const i = l.indexOf(':'), b = fs.readFileSync(l.slice(i + 1)), e = Bun.deflateSync(b, { library: 'libdeflate', level: 12 });
    if (Buffer.compare(zlib.inflateRawSync(e), b)) throw new Error('не збігається після розпакування: ' + l);
    fs.writeFileSync(out + '/' + l.slice(0, i) + '.z', e);
}
