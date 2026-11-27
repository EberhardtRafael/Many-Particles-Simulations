"use client";

import { useEffect, useState } from "react";
import Canvas from "./Canvas";
import { rungeKutta, interaction } from "../lib/mechanics";

const CANVAS_WIDTH = 500;
const CANVAS_HEIGHT = 500;
const PROTON_TO_ELECTRON_MASS_RATIO = 1836.15267343;

const particle = (x, y, vx, vy, mass, color, charge) => ({
  x,
  y,
  vx,
  vy,
  mass,
  color,
  charge,
});

const particleFactory = (number, configs) => {
  const groupOfParticles = [];

  for (let i = 0; i < number; i++) {
    groupOfParticles.push(
      particle(
        configs.positions[i][0] || 0,
        configs.positions[i][1] || 0,
        configs.velocities[i][0] || 0,
        configs.velocities[i][1] || 0,
        configs.masses[i] || 0,
        configs.colors[i] || 0,
        configs.charges[i] || 0
      )
    );
  }

  return groupOfParticles;
};

const generateInitialPositions = (numberOfParticles, particleRadius) =>
  Array.from({ length: numberOfParticles }, () => [
    2 * particleRadius + Math.random() * (CANVAS_WIDTH - 2 * particleRadius),
    2 * particleRadius + Math.random() * (CANVAS_HEIGHT - 2 * particleRadius),
  ]);

const generateInitialVelocities = (numberOfParticles) =>
  Array.from({ length: numberOfParticles }, () => [0, 0]);

const generateCharges = (numberOfParticles) =>
  Array.from({ length: numberOfParticles }, () =>
    Math.ceil((Math.random() - 0.5) * 2) < 1 ? -1 : 1
  );

const generateMasses = (chargeVector) =>
  chargeVector.map((charge) => {
    if (charge < 0) return (1 / PROTON_TO_ELECTRON_MASS_RATIO) * 100;
    if (charge > 0) return 100;
    return 0;
  });

const attributeColorToParticles = (chargeVector) =>
  chargeVector.map((charge) => {
    if (charge < 0) return "red";
    if (charge > 0) return "yellow";
    return "white";
  });

const clearCanvas = (ctx) => {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
};

export default function Simulation() {
  const [time, setTime] = useState(0);
  const [numberOfParticles, setNumberOfParticles] = useState(0);
  const [useElectricalCharge] = useState(true);
  const [particles, setParticles] = useState([]);
  const [particleRadius] = useState(1);

  const setInitialConditions = () => {
    const chargesVector = useElectricalCharge
      ? generateCharges(numberOfParticles)
      : Array(numberOfParticles).fill(0);

    const configs = {
      positions: generateInitialPositions(numberOfParticles, particleRadius),
      velocities: generateInitialVelocities(numberOfParticles),
      masses: generateMasses(chargesVector),
      colors: attributeColorToParticles(chargesVector),
      charges: chargesVector,
    };

    setParticles(particleFactory(numberOfParticles, configs));
    setTime(0);
  };

  const draw = (ctx) => {
    clearCanvas(ctx);

    particles.forEach((p) => {
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, particleRadius, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  const handleTrajectories = () => {
    if (!particles.length) return;

    const trajectory = particles.map((p) =>
      rungeKutta(
        particles,
        p,
        particleRadius,
        interaction,
        1,
        1,
        CANVAS_WIDTH,
        CANVAS_HEIGHT
      )
    );

    const configs = {
      positions: trajectory.map((coordinates) => coordinates[0]),
      velocities: trajectory.map((coordinates) => coordinates[1]),
      masses: particles.map((p) => p.mass),
      colors: particles.map((p) => p.color),
      charges: particles.map((p) => p.charge),
    };

    setParticles(particleFactory(particles.length, configs));
  };

  useEffect(() => {
    const interval = setInterval(() => {
      setTime((t) => t + 1);
      handleTrajectories();
    }, 10);

    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [particles]);

  const setParticlesCardinality = (event) => {
    event.preventDefault();
    setNumberOfParticles(parseInt(event.target[0].value, 10) || 0);
  };

  return (
    <div>
      <div className="controls">
        <form onSubmit={setParticlesCardinality}>
          <label htmlFor="numberOfParticles">Number of particles </label>
          <input id="numberOfParticles" type="number" min="1" />
        </form>
        <button onClick={setInitialConditions} disabled={!numberOfParticles}>
          Start Simulation
        </button>
      </div>
      <p>Seconds: {time / 100}</p>
      <Canvas
        draw={particles.length ? draw : clearCanvas}
        width={CANVAS_WIDTH}
        height={CANVAS_HEIGHT}
      />
    </div>
  );
}
