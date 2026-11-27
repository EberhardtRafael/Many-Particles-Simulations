"use client";

import useCanvas from "./useCanvas";

const Canvas = ({ draw, options = {}, width = 500, height = 500, ...rest }) => {
  const canvasRef = useCanvas(draw, options);

  return <canvas ref={canvasRef} width={width} height={height} {...rest} />;
};

export default Canvas;
