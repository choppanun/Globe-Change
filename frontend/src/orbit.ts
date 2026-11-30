import { degreesLat, degreesLong, eciToGeodetic, gstime, propagate, twoline2satrec, type SatRec } from "satellite.js";

export interface OrbitSample {
  time: Date;
  lon: number; // degrees, [-180, 180]
  lat: number; // degrees
  heightKm: number;
}

function parse(tle: [string, string]): SatRec {
  const satrec = twoline2satrec(tle[0], tle[1]);
  // satellite.js parses garbage without complaint (error 0, NaN elements), so check both.
  if (satrec.error !== 0 || !Number.isFinite(satrec.no) || satrec.no <= 0) {
    throw new Error(`Invalid TLE (SGP4 error ${satrec.error})`);
  }
  return satrec;
}

function sample(satrec: SatRec, t: Date): OrbitSample {
  const pv = propagate(satrec, t);
  if (!pv || typeof pv.position !== "object") {
    throw new Error(`SGP4 propagation failed at ${t.toISOString()}`);
  }
  const geo = eciToGeodetic(pv.position, gstime(t));
  const out = { time: t, lon: degreesLong(geo.longitude), lat: degreesLat(geo.latitude), heightKm: geo.height };
  if (![out.lon, out.lat, out.heightKm].every(Number.isFinite)) {
    throw new Error(`SGP4 produced a non-finite position at ${t.toISOString()}`);
  }
  return out;
}

/** Sub-satellite point and altitude at instant `t`. */
export function positionAt(tle: [string, string], t: Date): OrbitSample {
  return sample(parse(tle), t);
}

/** Samples every `stepS` seconds over [center - halfWindowMin, center + halfWindowMin]. */
export function sampleOrbit(tle: [string, string], center: Date, halfWindowMin = 50, stepS = 30): OrbitSample[] {
  const satrec = parse(tle);
  const half = halfWindowMin * 60;
  const out: OrbitSample[] = [];
  for (let s = -half; s <= half; s += stepS) {
    out.push(sample(satrec, new Date(center.getTime() + s * 1000)));
  }
  return out;
}
