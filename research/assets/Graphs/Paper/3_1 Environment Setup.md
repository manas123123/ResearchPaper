\subsection{Environment Setup}

The experimental environment is based on the ASU Downtown 1 (ASUDT1) scenario from the Vision-Aided Wireless Communications (ViWi) dataset framework \cite{9128579, remcom2025}. The ASUDT1 scenario represents a realistic multi-user urban vehicular environment designed for vision-aided mmWave communication research. It models a busy downtown street with vehicles and urban infrastructure that frequently create blockage events, making it suitable for studying LoS and NLoS communication conditions in vehicular networks.

The environment contains two roadside base stations operating at 28 GHz and positioned approximately 80 m apart on opposite sides of the street. Each base station is equipped with a mmWave antenna array and three RGB cameras, resulting in a total of six cameras deployed throughout the scenario. The cameras provide overlapping fields of view and capture the traffic environment from multiple perspectives, enabling continuous monitoring of vehicle movements and potential blockage sources.

A total of 60 vehicles, including cars, buses, and trucks, move along four traffic lanes with varying speeds and trajectories. Each vehicle is equipped with a mmWave receiver, while larger vehicles act as dynamic blockers, creating realistic variations in channel conditions and blockage patterns typical of V2X environments.

The ViWi framework provides synchronized visual and wireless data, including RGB images captured by the cameras and corresponding mmWave channel information, enabling vision-aided blockage prediction in a realistic vehicular communication setting.
